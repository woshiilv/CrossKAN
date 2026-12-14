"""Adapters for the archived neural forecasting baselines. Decoder future entries are zero."""
import ast
import copy
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn

NAMES=['DLinear','iTransformer','PatchTST','Transformer','Informer','Nonstationary_Transformer','FEDformer','TimesNet']
def archive_module(path,name):
    spec=importlib.util.spec_from_file_location('crosskan_benchmark_'+name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def original_transformer(path,n,dim,width):
    tree=ast.parse(path.read_text(encoding='utf-8-sig'));classes=[node for node in tree.body if isinstance(node,ast.ClassDef) and node.name in {'Transformer','TransformerEncoder','TransformerDecoder'}]
    if len(classes)!=3:raise RuntimeError('Unexpected archived Transformer definitions')
    # Archived nn.MultiheadAttention consumes (time,batch,channels) by default; surrounding code is batch-first.
    for cls in classes:
        for node in ast.walk(cls):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='MultiheadAttention':
                node.keywords.append(ast.keyword(arg='batch_first',value=ast.Constant(True)))
    namespace=dict(nn=nn,torch=torch,look_back=24,T=4)
    exec(compile(ast.fix_missing_locations(ast.Module(body=classes,type_ignores=[])),str(path),'exec'),namespace)
    return namespace['Transformer'](n,dim,width,8,.1,2,4)

def independent_timesblock(self,x):
    # At evaluation, period selection must not depend on later test origins in the same minibatch.
    # Group matching frequencies to obtain the batch-one computation without thousands of single forwards.
    if self.training:return type(self).forward(self,x)
    b,t,d=x.shape
    amp=torch.fft.rfft(x,dim=1).abs().mean(-1)
    f=torch.topk(amp[:,1:],self.k,dim=1).indices+1
    weight=amp.gather(1,f).softmax(1)
    terms=torch.zeros_like(x)
    for freq in torch.unique(f).tolist():
        rows,pos=torch.where(f==freq)
        per=t//freq;length=((t+per-1)//per)*per
        v=nn.functional.pad(x[rows],(0,0,0,length-t))
        v=v.reshape(len(rows),length//per,per,d).permute(0,3,1,2).contiguous()
        v=self.conv(v).permute(0,2,3,1).reshape(len(rows),length,d)[:,:t]
        terms[rows]+=v*weight[rows,pos,None,None]
    return x+terms

class Forecaster(nn.Module):
    def __init__(self,net,name):
        super().__init__();self.net=net;self.name=name
    def forecast(self,x):
        if self.name=='Transformer':return self.net(x).unsqueeze(-1)
        dec=torch.cat([x[:,-12:],x.new_zeros((len(x),4,x.shape[2]))],dim=1)
        out=self.net(x,None,dec,None)
        if isinstance(out,tuple):out=out[0]
        return out[:,-4:,-1:]

def factory(source,name,n,dim,width):
    base=Path(source)
    if not (base/'models'/'Informer.py').exists():
        base=next(p.parent.parent for p in base.rglob('models/Informer.py') if p.parent.parent.name=='对比模型' and '泛化' not in str(p))
    if str(base.resolve()) not in sys.path:sys.path.insert(0,str(base.resolve()))
    if name=='Transformer':net=original_transformer(base/'Transformer.py',n,dim,width)
    else:
        cfg=SimpleNamespace(task_name='long_term_forecast',features='MS',enc_in=n,dec_in=n,c_out=n,
            batch_size=256,seq_len=24,label_len=12,pred_len=4,d_model=dim,d_ff=width,e_layers=2,d_layers=1,n_heads=8,
            dropout=.1,activation='gelu',embed='timeF',freq='h',distil=True,output_attention=False,factor=3,
            channel_independence=1,moving_avg=7,individual=False,top_k=2,num_kernels=2,
            p_hidden_dims=[32,32],p_hidden_layers=2,embed_type=0,use_norm=True)
        module=archive_module(base/'models'/f'{name}.py',name)
        net=module.Model(cfg)
        if name=='DLinear':
            # The archive constructs an LSTM but never calls it in encoder() or forecast().
            del net.lstm
        if name=='TimesNet':
            for block in net.model:block.forward=types.MethodType(independent_timesblock,block)
    return Forecaster(net,name)
