"""Run one warm-started German source-and-value LoRA using native, pinned Halo SFT."""

import ast
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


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


def inspect_supervision(tok, row, batch, j):
    """Independently recover the expected spans from the native collator's shifted-LM labels."""
    from freeformat import question
    from pointer import prefix

    attn = batch["attention_mask"][j].bool()
    labels = batch["labels"][j]
    ids = batch["input_ids"][j]
    need(bool((labels[~attn] == -100).all()), "Padding target is active")
    actual_labels = labels[attn].tolist()
    actual_ids = ids[attn].tolist()
    history = prefix(tok, question(row["messages"]))
    fields = [("source", "Quelle: [", row["source_id"], "]"), ("value", "\nWert: ", row["value"], "")]
    if "evidence" in row:
        fields.append(("evidence", "\nBelegstelle: ", row["evidence"], ""))
    expected, spans = "", {}
    for name, lead, value, end in fields:
        expected += lead
        spans[name] = (len(expected), len(expected) + len(value))
        expected += value + end
    ref = tok(expected, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    answer = ref["input_ids"] + [tok.convert_tokens_to_ids("<|return|>")]
    need(actual_ids == history + answer, "Native path changed or truncated the dialogue")
    need(actual_labels == [-100]*len(history) + answer, "Native path changed the final-answer mask")
    need(tok.decode(actual_ids[len(history):-1]) == expected, "Collated answer differs from reviewed text")
    counts = {}
    for name, (start, end) in spans.items():
        indexes = [k for k,(a,b) in enumerate(ref["offset_mapping"]) if a < end and b > start]
        covered = {c for k in indexes for c in range(max(start,ref["offset_mapping"][k][0]), min(end,ref["offset_mapping"][k][1]))}
        need(covered == set(range(start,end)), f"Unrepresented characters in {name}")
        need(all(actual_labels[len(history)+k] == ref["input_ids"][k] for k in indexes), f"Masked {name} field")
        counts[name] = len(indexes)
    return dict(id=row["id"], supervised_field_tokens=counts, final_closer=actual_labels[-1],
                prompt_tokens_masked=len(history), padding_tokens_masked=len(labels)-len(actual_ids),
                untruncated_length=len(actual_ids), supervised_count=len(answer))


def prepare(root, snapshot, inputs, source, work, arm):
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
    from pointer import wire
    from freeformat import encoded
    manifest=read(root/'train-manifest.json')
    N=manifest['unique_per_arm']
    need(arm=='joint' and N==216 and snapshot.name==manifest['revision'], 'Invalid arm or base')
    for name, pin in manifest['native'].items():
        need(digest(source/name)==pin, 'Unexpected source revision for '+name)
    for name, pin in [('pointer.py',manifest['pointer_sha256']),('freeformat.py',manifest['freeformat_sha256']),('recipe.yaml',manifest['recipe_sha256']),
                      ('harmony-ap2.jinja','12f518f81c2addb85ddc42372ec10257fdd532ddbe117c381ae195d2204458fb')]:
        need(digest(root/name)==pin, 'Unexpected bundle asset '+name)
    need(digest(inputs/'train.jsonl')==manifest['arms'][arm], 'Training file changed')
    need(manifest['initial_files']=={'adapter_model.safetensors': '35c4b9b94680c0760705469c8694e13bcfbf87e7176f2f6283bb93a98f9af2aa', 'adapter_config.json': 'a518c6768709682b7cb2f924151c30e735137d57985e8e50a6a2758c1336d2d9'} and all(digest(inputs/k)==v for k,v in manifest['initial_files'].items()), 'Wrong source checkpoint')
    cfg0=read(inputs/'adapter_config.json')
    need(cfg0['base_model_name_or_path']==manifest['model'] and cfg0['revision']==manifest['revision'] and cfg0['r']==8 and cfg0['lora_alpha']==16 and set(cfg0['target_modules'])=={'q_proj','k_proj','v_proj','o_proj'}, 'Incompatible LoRA')
    mixed=list(map(json.loads,(inputs/'train.jsonl').read_bytes().splitlines()))
    need([r['id'] for r in mixed]==manifest['row_ids'][arm],'Frozen sample order differs')
    tok=AutoTokenizer.from_pretrained(snapshot,token=False,local_files_only=True)
    template=root/'harmony-ap2.jinja'
    need(digest(snapshot/'tokenizer.json')=='0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3','Pinned tokenizer changed')
    tok.chat_template=template.read_text()
    cfg=AutoConfig.from_pretrained(snapshot,token=False,local_files_only=True)
    gen=GenerationConfig.from_pretrained(snapshot,token=False,local_files_only=True) if (snapshot/'generation_config.json').is_file() else None
    eos=resolve_eos_token_ids(tok,cfg,gen)
    examples=[];filehash=hashlib.sha256();ids_seen=set();largest=0;total=0
    for row in mixed:
        uid=row['id']
        need(uid not in ids_seen,'Repeated training id')
        ids_seen.add(uid)
        need('evidence' not in row, 'Wrong final-answer condition')
        history,answer=encoded(tok,row)
        seq=history+answer
        ex=dict(input_ids=seq,attention_mask=[1]*len(seq),labels=[-100]*len(history)+answer)
        examples.append(ex)
        filehash.update(wire([uid,seq,answer])+b'\n')
        largest=max(largest,len(seq));total+=len(seq)
    supervised=sum(sum(x!=-100 for x in e['labels']) for e in examples)
    need(len(examples)==N and largest<=1024,'Wrong train population or context')
    prep=PreprocessingConfig(model_name_or_path=manifest['model'],conversation_field='messages',max_length=2048,reasoning_effort_field='reasoning_effort',train_on_completions_only=True,assistant_message_template='<|channel|>final<|message|>',chat_template=tok.chat_template)
    stamp=PreprocessedDatasetMetadata(model_name=manifest['model'],tokenizer_vocab_size=len(tok),rendered_chat_template=tok.chat_template,
              eos_token_ids=sorted(eos),final_turn_closer_ids=resolve_final_turn_closers(tok,eos,template_owner=tok),
              max_length=2048,train_on_completions_only=True,total_train_examples=N,config=asdict(prep))
    dataset=work/'pretokenized'
    DatasetDict({'train':Dataset.from_list(examples)}).save_to_disk(str(dataset));write_stamped_sidecar(str(dataset/'metadata.json'),stamp)
    yaml=YAML(typ='safe')
    recipe=yaml.load((root/'recipe.yaml').read_text())
    recipe.update(dataset=str(dataset),chat_template=str(template),output_dir=str(work/'trainer'),
                  max_steps=54,save_steps=54,num_train_epochs=2,warmup_steps=3,pad_to_multiple_of=1024)
    eff=work/'effective.yaml'
    with eff.open('x') as out:
        yaml.dump(recipe,out)
    parser=HaloArgumentParser((SFTScriptArguments,SFTConfig,ModelArguments,ParallelismArguments))
    args,train,mdl,_=parser.parse_dict(parser.load_values([str(eff)]))
    need(mdl.use_peft and mdl.lora_r==8 and mdl.lora_alpha==16 and set(mdl.lora_target_modules)=={'q_proj','k_proj','v_proj','o_proj'}
         and mdl.model_revision==manifest['revision'] and mdl.model_name_or_path==manifest['model']
         and train.per_device_train_batch_size==2 and train.gradient_accumulation_steps==4 and train.max_steps==54 and train.warmup_steps==3 and train.learning_rate==1e-4
         and train.num_train_epochs==2 and train.seed==manifest['seed'] and train.data_seed==manifest['seed'] and train.pad_to_multiple_of==1024
         and args.train_on_completions_only and not train.packing and not train.push_to_hub and not train.report_to, 'Native recipe mismatch')
    native,coll=native_data(source,load_preprocessed_dataset(str(dataset)),load_preprocessed_metadata(str(dataset)),args,train,mdl,tok,cfg,gen)
    from warmstart import BatchAudit
    audit=BatchAudit(coll,native)
    row_proofs=[]
    for i in range(0,N,2):
        batch = audit([native[i],native[i+1]])
        for j in (0,1):
            row_proofs.append(inspect_supervision(tok, mixed[i+j], batch, j))
    need(audit.rows==N and audit.nonpadding==total and audit.padded==1024*N,'Native preflight counts disagree')
    return dict(train_sha256=manifest['arms'][arm],arm=arm,matched_dialogues=N,rows_per_epoch=N,
                input_tokens_per_epoch=total,target_tokens_per_epoch=supervised,max_input_tokens=largest,padded_token_slots_per_epoch=audit.padded,
                tokenized_train_sha256=filehash.hexdigest(), field_proofs=row_proofs)


def export(work,inputs,stats,manifest):
    import torch
    from safetensors.torch import load_file
    cp=work/'trainer/checkpoint-54'
    state=read(cp/'trainer_state.json')
    losses=[x for x in state['log_history'] if 'loss' in x]
    need([x['step'] for x in losses] == list(range(1,55)) and state['global_step']==54 and math.isclose(state['epoch'],2.0),
         'Native trainer did not complete two epochs')
    need(all(math.isfinite(x['loss']) and x['loss']>=0 and math.isfinite(x['grad_norm']) for x in losses)
         and any(x['grad_norm']>0 for x in losses) and losses[-1]['num_unmasked_output_tokens_seen']==stats['target_tokens_per_epoch']*2
         and losses[-1]['num_attended_tokens_seen']==stats['input_tokens_per_epoch']*2,'Invalid training metrics or masks')
    warm=read(work/'warm.json')
    need(warm['attended_tokens']==stats['input_tokens_per_epoch']*2 and warm['padded_token_slots']==432*1024,'Measured token totals differ')
    need(read(cp/'training_provenance.json').get('gpt_oss_attention_sinks')=='live','Attention sinks differ')
    cfg=read(cp/'adapter_config.json')
    need(cfg['base_model_name_or_path']==manifest['model'] and cfg['revision'] in (None,manifest['revision']), 'Checkpoint basis differs')
    cfg['revision']=manifest['revision']
    before=load_file(str(inputs/'adapter_model.safetensors'))
    after=load_file(str(cp/'adapter_model.safetensors'))
    need(set(before)==set(after) and len(after)==192,'Export matrix keys changed')
    changed=0
    for name,value in after.items():
        need(value.shape==before[name].shape and torch.isfinite(value).all().item(),'Invalid export tensor '+name)
        changed+=int(not torch.equal(value,before[name].to(value.dtype)))
    need(changed==192,'Expected all LoRA tensors to change')
    out=work/'adapter'
    out.mkdir()
    (out/'adapter_config.json').write_text(json.dumps(cfg,sort_keys=True)+'\n')
    shutil.copyfile(cp/'adapter_model.safetensors',out/'adapter_model.safetensors')
    stats.update(warm,steps=54,epochs=2,changed_matrices=changed,adapter_sha256=digest(out/'adapter_model.safetensors'),
                 initial_adapter_sha256=digest(inputs/'adapter_model.safetensors'),start_from='source_448',loss_first=losses[0]['loss'],loss_last=losses[-1]['loss'],
                 gradient_max=max(x['grad_norm'] for x in losses),supervised_tokens=stats["target_tokens_per_epoch"]*2,training_seed=manifest["seed"])
    return out,stats


def run(root:Path,snapshot:Path,inputs:Path,arm:str):
    root,snapshot,inputs=map(lambda p:Path(p).resolve(),(root,snapshot,inputs))
    source=Path(os.environ.get('HALO_NATIVE_SOURCE','/workspace')).resolve()
    work=inputs.parent/('training-'+arm)
    work.mkdir(exist_ok=False)
    sys.path[:0]=[str(root),str(source)]
    stats=prepare(root,snapshot,inputs,source,work,arm)
    env=dict(os.environ,HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',
             PYTHONPATH=os.pathsep.join([str(root),str(source),os.environ.get('PYTHONPATH','')]))
    print('HALO_MATCHED_PREFLIGHT '+json.dumps({k:v for k,v in stats.items() if k!='field_proofs'},sort_keys=True),flush=True)
    started=time.monotonic()
    subprocess.run([sys.executable,str(root/'warmstart.py'),str(source),str(work/'effective.yaml'),str(inputs),str(work/'warm.json')],
                   check=True,cwd=source,env=env)
    stats['train_process_seconds']=round(time.monotonic()-started,3)
    return export(work,inputs,stats,read(root/'train-manifest.json'))
