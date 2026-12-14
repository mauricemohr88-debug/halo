"""Exact parent data-loader functions extracted from the archived training worker."""
import ast
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from pointer import letter_tokens, prefix, wire
HERE = Path(__file__).resolve().parent
PROTO = json.loads((HERE / 'protocol.json').read_text())
N, STEPS = 3584, 448
proof = SimpleNamespace(REV=PROTO['revision'], TEMPLATE_SHA='12f518f81c2addb85ddc42372ec10257fdd532ddbe117c381ae195d2204458fb')
def need(ok,msg):
    if not ok: raise ValueError(msg)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def native_data(source, ds, stamp, args, train, mdl, tok, cfg, gen):
    from halo.data.preprocessed.metadata import verify_preprocessed_dataset
    from halo.data.collators.collator_rules import evaluation_batch_size
    from halo.data.collators.factory import select_data_collator
    from halo.data.turn_markers import resolve_eos_token_ids
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
    script=(source/'scripts/training/sft.py').read_text()
    chosen={'_prepare_text_data','_flat_text_collator','_verify_metadata','_packs_rows'}
    parts=[ast.get_source_segment(script, n) for n in ast.parse(script).body if isinstance(n,ast.FunctionDef) and n.name in chosen]
    need(len(parts)==4,'Native Halo SFT helper contract changed')
    env=dict(verify_preprocessed_dataset=verify_preprocessed_dataset,evaluation_batch_size=evaluation_batch_size,
             select_data_collator=select_data_collator,resolve_eos_token_ids=resolve_eos_token_ids)
    exec(compile('from __future__ import annotations\n'+'\n'.join(parts),'<pinned-halo-loader>','exec'),env)
    rows,_,_,coll=env['_prepare_text_data'](ds,stamp,args,train,mdl,tok,tok,SimpleNamespace(is_cp_mode=False,pp_size=1,sp_size=1),cfg,gen)
    if coll is None:
        coll=DataCollatorForLanguageModeling(pad_token_id=tok.pad_token_id,padding_free=False,pad_to_multiple_of=train.pad_to_multiple_of)
    return rows,coll

def setup(snapshot,work,source):
    from datasets import Dataset,DatasetDict
    from ruamel.yaml import YAML
    from transformers import AutoConfig,AutoTokenizer,GenerationConfig
    from trl import SFTConfig
    from halo.configs.parser import HaloArgumentParser
    from halo.configs.sft import SFTScriptArguments
    from halo.configs.script_arguments import ModelArguments
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.data.preprocessed.metadata import PreprocessingConfig,PreprocessedDatasetMetadata,load_preprocessed_metadata
    from halo.data.preprocessed.shard_index import write_stamped_sidecar
    from halo.data.sources.loading import load_preprocessed_dataset
    from halo.data.chat_render import resolve_final_turn_closers
    from halo.data.turn_markers import resolve_eos_token_ids
    from mixed import materialize
    mixed, data_stats = materialize(work, PROTO)
    need(data_stats['mixed_sha256']==PROTO['mixed_sha'], 'Training data release differs')
    tok=AutoTokenizer.from_pretrained(snapshot,token=False,local_files_only=True)
    template=HERE/'harmony-ap2.jinja'
    need(digest(template)==proof.TEMPLATE_SHA and digest(snapshot/'tokenizer.json')==PROTO['tokenizer_sha'],'Tokenizer changed')
    tok.chat_template=template.read_text()
    cfg=AutoConfig.from_pretrained(snapshot,token=False,local_files_only=True)
    gen=GenerationConfig.from_pretrained(snapshot,token=False,local_files_only=True) if (snapshot/'generation_config.json').is_file() else None
    eos=resolve_eos_token_ids(tok,cfg,gen)
    examples=[];filehash=hashlib.sha256();ids_seen=set();largest=0;total=0
    for row in mixed:
        uid=row['id'];msgs=row['messages'];docids=row['visible_sources'];label=row['target_letter']
        need(uid not in ids_seen,'Repeated training id');ids_seen.add(uid)
        y=letter_tokens(tok,len(docids))[ord(label)-ord('A')]
        history=prefix(tok,msgs)
        ex=dict(input_ids=history+[y],attention_mask=[1]*(len(history)+1),labels=[-100]*len(history)+[y])
        examples.append(ex);filehash.update(wire([uid,ex['input_ids'],y])+b'\n')
        largest=max(largest,len(history)+1);total+=len(history)+1
    need(len(examples)==N and largest<=2048,'Wrong train population or context')
    prep=PreprocessingConfig(model_name_or_path=PROTO['model'],conversation_field='messages',max_length=2048,reasoning_effort_field='reasoning_effort',train_on_completions_only=True,assistant_message_template='<|channel|>final<|message|>',chat_template=tok.chat_template)
    stamp=PreprocessedDatasetMetadata(model_name=PROTO['model'],tokenizer_vocab_size=len(tok),rendered_chat_template=tok.chat_template,
              eos_token_ids=sorted(eos),final_turn_closer_ids=resolve_final_turn_closers(tok,eos,template_owner=tok),
              max_length=2048,train_on_completions_only=True,total_train_examples=N,config=asdict(prep))
    dataset=work/'pretokenized'
    DatasetDict({'train':Dataset.from_list(examples)}).save_to_disk(str(dataset));write_stamped_sidecar(str(dataset/'metadata.json'),stamp)
    yaml=YAML(typ='safe');recipe=yaml.load((HERE/'recipe.yaml').read_text())
    recipe.update(dataset=str(dataset),chat_template=str(template),output_dir=str(work/'trainer'),max_length=2048,max_steps=STEPS,save_steps=STEPS,num_train_epochs=1,
                  per_device_train_batch_size=2,gradient_accumulation_steps=4,learning_rate=0.00006,warmup_steps=24,lr_scheduler_type='cosine',disable_tqdm=True,
                  assistant_message_template='<|channel|>final<|message|>',train_on_last_assistant_only=False)
    eff=work/'effective.yaml'
    with eff.open('x') as out:yaml.dump(recipe,out)
    parser=HaloArgumentParser((SFTScriptArguments,SFTConfig,ModelArguments,ParallelismArguments))
    args,train,mdl,_=parser.parse_dict(parser.load_values([str(eff)]))
    need(mdl.use_peft and mdl.lora_r==8 and mdl.lora_alpha==16 and set(mdl.lora_target_modules)=={'q_proj','k_proj','v_proj','o_proj'} and
         mdl.model_revision==proof.REV and mdl.model_name_or_path==PROTO['model'] and train.per_device_train_batch_size*train.gradient_accumulation_steps*train.max_steps==N and
         args.train_on_completions_only and not train.packing and not train.push_to_hub and not train.report_to,'Unexpected native recipe')
    native,coll=native_data(source,load_preprocessed_dataset(str(dataset)),load_preprocessed_metadata(str(dataset)),args,train,mdl,tok,cfg,gen)
    for i in range(0,N,2):
        actual=coll([native[i],native[i+1]])
        for j in range(2):
            ex=examples[i+j];mask=actual['attention_mask'][j].bool()
            need(actual['input_ids'][j][mask].tolist()==ex['input_ids'] and actual['labels'][j][mask].tolist()==ex['labels']
                 and (actual['labels'][j][~mask]==-100).all().item(),'Native paired-batch loss mask diverges')
    return tok,dict(**data_stats,train_rows=N,steps=STEPS,epochs=1,effective_batch=8,supervised_per_epoch=N,prior_supervised_tokens=0,
                    input_tokens_per_epoch=total,max_input_tokens=largest,tokenized_train_sha256=filehash.hexdigest())
