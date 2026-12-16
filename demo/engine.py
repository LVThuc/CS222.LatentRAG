import gc
import re
import time

import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer, AutoModelForCausalLM
from model.latentrag import LatentRAG
from model.infer_inputs_outputs import IterationRecord
from retriever.encoder import Encoder
from retriever.torch_retriever_gpu import ChunkItem
from demo.index import Index

PROMPT = ("Answer the given question. "
                    "You must conduct reasoning inside <think> and </think> first every time you get new information. "
                    "After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>. "
                    "You can search as many times as your want. "
                    "If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n")


class LiveLatent(LatentRAG):
    def _next_token_id_choice(self,*args,**kwargs):
        self.emit("Latent thought","4 latent tokens")
        return super()._next_token_id_choice(*args,**kwargs)

    def _subquery_embedding_generation(self,*args,**kwargs):
        self.emit("Latent query","16 latent tokens")
        return super()._subquery_embedding_generation(*args,**kwargs)


class Engine:
    def __init__(self):
        self.parked={}

    mode=None
    model=None
    encoder=None
    index=None

    def load(self,mode):
        if self.mode==mode:
            return
        if self.mode:
            self.parked[self.mode]=(self.model.cpu(),self.encoder.cpu())
        self.model=self.encoder=self.mode=None
        gc.collect()
        torch.cuda.empty_cache()
        if mode in self.parked:
            model,encoder=self.parked.pop(mode)
            self.model,self.encoder=model.cuda(),encoder.cuda()
            self.mode=mode
            return
        cfg=OmegaConf.load('models/adapter/training_config.yaml')
        cfg.model.model_name_or_path='models/base'
        cfg.retriever.encoder_name_or_path='models/encoder'
        cfg.model.attn_implementation=cfg.retriever.attn_implementation='sdpa'
        if mode=='latent':
            cfg.model.lora.lora_name_or_path='models/adapter'
            for key in ('projector_path','self_thought_projector_path','self_subquery_projector_path'):
                cfg.model[key]='models/adapter'
            cfg.retriever.encoder_lora.lora_name_or_path='models/adapter/encoder'
            self.model=LiveLatent.load(cfg).eval()
            self.encoder=Encoder.load(cfg,use_lora=True).eval()
            self.model.set_encoder(self.encoder)
        else:
            self.tokenizer=AutoTokenizer.from_pretrained('models/search')
            if not self.tokenizer.chat_template:
                self.tokenizer.chat_template=AutoTokenizer.from_pretrained('models/base').chat_template
            self.model=AutoModelForCausalLM.from_pretrained('models/search',dtype=torch.bfloat16,
                device_map={'':'cuda:0'},attn_implementation='sdpa').eval()
            self.encoder=Encoder.load(cfg).eval()
        self.mode=mode

    def retrieve(self,q,emit):
        emit('Searching','Wikipedia 2018')
        docs=[ChunkItem(*row) for row in self.index.search(q)]
        emit('Results',[d.text for d in docs])
        return docs

    @torch.inference_mode()
    def run(self,mode,question,send):
        send('Loading',mode,0)
        self.load(mode)
        if self.index is None:
            self.index=Index()
        torch.cuda.synchronize()
        start=time.monotonic()
        def emit(label,value):
            send(label,value,time.monotonic()-start)
        emit('Start','')
        if mode=='latent':
            record=IterationRecord('live',question)
            self.model.emit=emit
            for _ in range(5):
                record,_=self.model.generate(record)
                if record.answer is not None:
                    emit('Answer',record.answer)
                    return
                record.chunk_items.append(self.retrieve(record.subquery_embeddings[-1],emit))
        else:
            self.search(question,emit)

    def search(self,question,emit):
        tok=self.tokenizer
        prompt=tok.apply_chat_template([{'role':'user','content':PROMPT.format(question=question)}],
                                       tokenize=False,add_generation_prompt=True)
        cache=None
        for turn in range(5):
            ids=tok(prompt,return_tensors='pt',add_special_tokens=False).input_ids.cuda()
            generated=[]
            for step in range(512):
                output=self.model(input_ids=ids,past_key_values=cache,use_cache=True,logits_to_keep=1)
                cache=output.past_key_values
                ids=output.logits[:,-1].argmax(-1,keepdim=True)
                generated.append(ids.item())
                text=tok.decode(generated,skip_special_tokens=True)
                emit('Tokens',text)
                if '</answer>' in text or '</search>' in text or generated[-1]==tok.eos_token_id:
                    break
            answer=re.search(r'<answer>(.*?)</answer>',text,re.S)
            if answer:
                emit('Answer',answer[1].strip())
                return
            query=re.search(r'<search>(.*?)</search>',text,re.S)
            if not query or turn==4:
                emit('Error','Search-R1 stopped without a complete answer.')
                return
            q=query[1].strip()
            emit('Query',q)
            docs=self.retrieve(self.encoder.single_batch_encode([q]),emit)
            context=''
            for i,d in enumerate(docs,1):
                title,_,body=d.text.partition('\n')
                context+=f'Doc {i}(Title: {title}) {body}\n'
            prompt=tok.decode(generated[-1:])+f'\n<information>\n{context}</information>\n'
            if turn==3:
                prompt+='Provide the final answer now in <answer> tags.\n'
