#!/usr/bin/env python3
"""Prototipo NeurEYE: XLS-R congelado + regresión logística para audio <=10 s.
Consulte README.md. No contiene un clasificador clínico ya entrenado.
"""
from __future__ import annotations
import argparse
import collections
import csv
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

VERSION='1.0.0'
DEFAULT_MODEL='facebook/wav2vec2-xls-r-300m'


def json_write(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def text_hash(x):return hashlib.sha256(x.encode()).hexdigest()


def table_read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        delimiter='\t' if Path(path).suffix.lower()=='.tsv' else ','
        return list(csv.DictReader(f,delimiter=delimiter))


def prepare(args):
    output=args.output
    if output.exists():raise ValueError('La carpeta de salida ya existe; use otra para conservar la ejecución previa')
    source=args.manifest.resolve();root=(args.audio_root or source.parent).resolve()
    rows=[];excluded=[]
    for number,line in enumerate(table_read(source),1):
        reason=None;label=line.get('dysarthria_label','').strip()
        if label not in {'0','1'}:reason='missing_binary_label'
        if 'eligible_binary' in line and line['eligible_binary'].lower() not in {'true','1','yes'}:reason='not_eligible_binary'
        corpus=line.get('original_corpus','').strip()
        speaker=line.get('global_speaker_id') or (corpus+':'+line['speaker_id'] if corpus and line.get('speaker_id') else None)
        if not corpus or not speaker:reason='missing_corpus_or_speaker'
        if not reason and corpus!='TORGO' and not line.get('label_basis'):reason='missing_label_basis'
        raw=line.get('audio_path','')
        path=Path(raw).expanduser() if raw else None
        if path and not path.is_absolute():path=root/path
        if not path or not path.is_file():reason='missing_audio'
        if reason:excluded.append({'row':number,'reason':reason,'sample':line.get('sample_id')});continue
        raw_split=line.get('split',line.get('original_split','')).strip().lower()
        if raw_split in {'quarantine','unassigned'}:
            excluded.append({'row':number,'reason':raw_split});continue
        split={'dev':'validation','valid':'validation','test1':'test','test2':'test'}.get(raw_split,raw_split)
        if split and split not in {'train','validation','test'}:raise ValueError('Partición no reconocida: '+split)
        native=line.get('sample_id') or path.stem
        rows.append(dict(id=text_hash(corpus+'|'+native+'|'+str(path.resolve()))[:24],
            path=str(path.resolve()),speaker=speaker,y=int(label),corpus=corpus,
            language=line.get('language') or 'unknown',split=split,source_id=native,
            recording_group=line.get('recording_group_id') or '',split_group=line.get('split_group_id') or '',
            microphone=line.get('microphone') or '',task=line.get('task_type') or 'unknown',
            label_basis=line.get('label_basis') or 'TORGO cohort assignment'))
    if not rows:raise ValueError('No hay audios con etiqueta binaria válida; revise el CSV y las rutas')
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('El manifiesto repite entradas idénticas')
    # Selecciona una vista por emisión conocida. Comprueba etiquetas y splits primero.
    by_recording=collections.defaultdict(list)
    for r in rows:by_recording[r['recording_group'] or r['id']].append(r)
    selected=[]
    for group in by_recording.values():
        if len({r['y'] for r in group})>1:raise ValueError('Una emisión tiene etiquetas opuestas')
        official={r['split'] for r in group if r['split']}
        if len(official)>1:raise ValueError('Una emisión aparece en varias particiones')
        selected.append(min(group,key=lambda r:({'head':0,'headMic':0,'array':1,'arrayMic':1}.get(r['microphone'],2),r['id'])))
    if args.max_per_speaker:
        kept=[]
        for speaker in sorted({r['speaker'] for r in selected}):
            group=sorted((r for r in selected if r['speaker']==speaker),key=lambda r:text_hash(str(args.seed)+r['id']))
            kept.extend(group[:args.max_per_speaker])
        selected=kept
    validate_speaker_labels(selected)
    output.mkdir(parents=True)
    with (output/'manifest.jsonl').open('w',encoding='utf-8') as f:
        for r in sorted(selected,key=lambda r:r['id']):f.write(json.dumps(r,ensure_ascii=False)+'\n')
    json_write(output/'audit.json',{'input_rows':len(rows)+len(excluded),'selected_recordings':len(selected),
        'speakers':len({r['speaker'] for r in selected}),'excluded':excluded,
        'source_manifest':str(source),'note':'No disease diagnosis was converted to dysarthria.'})
    logging.info('Preparadas %d grabaciones de %d hablantes',len(selected),len({r['speaker'] for r in selected}))


def validate_speaker_labels(rows):
    labels=collections.defaultdict(set)
    for r in rows:labels[r['speaker']].add(r['y'])
    if any(len(x)>1 for x in labels.values()):
        raise ValueError('Este primer protocolo requiere una etiqueta binaria consistente por hablante')


def decode_audio(path,channel=0,max_seconds=300):
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):raise ValueError('Falta FFmpeg/ffprobe')
    result=subprocess.run(['ffprobe','-v','error','-select_streams','a:0','-show_entries',
        'stream=channels,sample_rate:format=duration','-of','json',str(path)],capture_output=True,text=True,check=True,timeout=60)
    info=json.loads(result.stdout);stream=info['streams'][0];channels=int(stream['channels'])
    if channel<0 or channel>=channels:raise ValueError('Canal fuera de rango')
    declared=float(info.get('format',{}).get('duration') or 0)
    if declared>max_seconds:raise ValueError(f'Audio >{max_seconds}s; extraiga una muestra del paciente')
    raw=subprocess.run(['ffmpeg','-v','error','-nostdin','-i',str(path),'-map','0:a:0','-vn',
        '-af',f'pan=mono|c0=c{channel}','-ar','16000','-t',str(max_seconds+1),
        '-c:a','pcm_f32le','-f','f32le','pipe:1'],capture_output=True,check=True,timeout=120).stdout
    audio=np.frombuffer(raw,dtype='<f4').copy()
    if not len(audio) or len(audio)/16000>max_seconds:raise ValueError('Audio vacío o demasiado largo')
    if not np.isfinite(audio).all():raise ValueError('Audio contiene NaN/Inf')
    if np.max(np.abs(audio))<1e-10:raise ValueError('Audio completamente silencioso')
    quality={'original_seconds':len(audio)/16000,'original_channels':channels,
        'selected_channel':channel,'rms':float(np.sqrt(np.mean(audio.astype(np.float64)**2))),
        'clipped_fraction':float(np.mean(np.abs(audio)>=.999))}
    return audio,quality


def crop_audio(audio,window_seconds=10.,min_seconds=2.):
    if not 0<min_seconds<=window_seconds:raise ValueError('Duraciones mín./máx. inválidas')
    if len(audio)<round(min_seconds*16000):raise ValueError(f'Muestra inferior a {min_seconds}s')
    maximum=round(window_seconds*16000);start=max(0,(len(audio)-maximum)//2)
    # No rellena ni repite audios cortos. Conserva las pausas dentro de la muestra.
    cropped=np.ascontiguousarray(audio[start:start+maximum],dtype=np.float32)
    if not np.isfinite(cropped).all() or np.max(np.abs(cropped))<1e-10:raise ValueError('La ventana seleccionada es silenciosa o inválida')
    return cropped,start/16000


class Encoder:
    """Encoder congelado; una muestra por pasada, sin padding que contamine el pooling."""
    def __init__(self,config,device='auto'):
        import torch
        from transformers import AutoConfig,AutoFeatureExtractor,AutoModel
        self.torch=torch;self.config=dict(config)
        if device=='auto':device='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        self.device=device
        model_id=config['model_id'];revision=config.get('revision')
        local=Path(model_id).is_dir()
        if local:
            model_id=str(Path(model_id).resolve());self.config['model_id']=model_id
        model_config=AutoConfig.from_pretrained(model_id,revision=None if local else revision,trust_remote_code=False)
        if local:
            weights=sorted(Path(model_id).glob('*.safetensors'))+sorted(Path(model_id).glob('pytorch_model*.bin'))
            if not weights:raise ValueError('Modelo local sin pesos')
            settings=[p for p in (Path(model_id)/'config.json',Path(model_id)/'preprocessor_config.json') if p.is_file()]
            resolved='local:'+text_hash(''.join(sha_file(p) for p in weights+settings))
            if revision and revision!=resolved:raise ValueError('El checkpoint local ha cambiado')
        else:resolved=getattr(model_config,'_commit_hash',None) or revision
        if not resolved:raise ValueError('No se pudo fijar la revisión del encoder')
        self.config['revision']=resolved
        self.processor=AutoFeatureExtractor.from_pretrained(model_id,revision=None if local else resolved,trust_remote_code=False)
        self.model=AutoModel.from_pretrained(model_id,revision=None if local else resolved,trust_remote_code=False,
            attn_implementation='eager').eval().to(device)
        for p in self.model.parameters():p.requires_grad_(False)
        layers=int(getattr(self.model.config,'num_hidden_layers',0))
        if not 1<=int(config['layer'])<=layers:raise ValueError(f'layer debe estar entre 1 y {layers}')

    def embed(self,audio):
        torch=self.torch
        inputs=self.processor(audio,sampling_rate=16000,return_tensors='pt',return_attention_mask=True)
        inputs={k:v.to(self.device) for k,v in inputs.items()}
        with torch.inference_mode():
            output=self.model(**inputs,output_hidden_states=True,return_dict=True)
            h=output.hidden_states[int(self.config['layer'])][0].float()
            mean=h.mean(dim=0)
            vector=mean if self.config['pooling']=='mean' else torch.cat([mean,h.std(dim=0,unbiased=False)])
        result=vector.cpu().numpy().astype(np.float32)
        if not np.isfinite(result).all():raise ValueError('Embedding no finito')
        return result


def assign_groups(rows):
    parent=list(range(len(rows)));seen={}
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,r in enumerate(rows):
        for kind,key in [('speaker',r['speaker']),('window',r.get('window_hash')),('file',r.get('file_hash')),('declared',r.get('split_group')),('prior_group',r.get('group'))]:
            if not key:continue
            token=(kind,key)
            if token in seen:parent[find(i)]=find(seen[token])
            else:seen[token]=i
    groups=collections.defaultdict(list)
    for i,r in enumerate(rows):groups[find(i)].append(i)
    for indices in groups.values():
        group=[rows[i] for i in indices]
        if len({r['y'] for r in group})>1:raise ValueError('Hablante o audio duplicado con etiquetas opuestas')
        splits={r.get('split') for r in group if r.get('split')}
        if 'test' in splits and len(splits)>1:raise ValueError('Fuga: un hablante/audio aparece en desarrollo y test')
        gid=text_hash('|'.join(sorted({r['speaker'] for r in group})))[:24]
        for r in group:r['group']=gid


def extract(args):
    if args.output.exists():raise ValueError('El archivo de características ya existe; use otra salida')
    rows=[json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    config=dict(model_id=args.model_id,revision=args.revision,layer=args.layer,pooling=args.pooling,
        window_seconds=args.window_seconds,min_seconds=args.min_seconds,channel=args.channel,
        sample_rate=16000,preprocessing_version=VERSION)
    encoder=Encoder(config,args.device);config=encoder.config
    args.cache.mkdir(parents=True,exist_ok=True)
    features=[];accepted=[];issues=[]
    for number,row in enumerate(rows,1):
        try:
            audio,quality=decode_audio(row['path'],args.channel)
            window,start=crop_audio(audio,args.window_seconds,args.min_seconds)
            whash=hashlib.sha256(window.astype('<f4').tobytes()).hexdigest()
            key=text_hash(json.dumps(config,sort_keys=True)+'|'+whash)
            cache=args.cache/(key+'.npy')
            if cache.is_file():vector=np.load(cache,allow_pickle=False)
            else:
                vector=encoder.embed(window)
                with cache.open('wb') as f:np.save(f,vector,allow_pickle=False)
            expected_dim=encoder.model.config.hidden_size*(2 if config['pooling']=='meanstd' else 1)
            if vector.shape!=(expected_dim,) or not np.isfinite(vector).all():raise ValueError('Caché de características inválida')
            row=dict(row,quality=quality,seconds=len(window)/16000,crop_start=start,
                window_hash=whash,file_hash=sha_file(row['path']))
            features.append(vector);accepted.append(row)
        except Exception as e:issues.append({'id':row['id'],'error':str(e)[-800:]})
        if number%50==0:logging.info('%d/%d audios; %d omitidos',number,len(rows),len(issues))
    if not accepted:raise ValueError('No se obtuvo ninguna característica utilizable')
    assign_groups(accepted)
    # El grafo se construye antes de deduplicar, para conservar las identidades conectadas.
    keep=[];seen=set()
    for i,r in enumerate(accepted):
        if r['window_hash'] not in seen:keep.append(i);seen.add(r['window_hash'])
    matrix=np.stack([features[i] for i in keep]);accepted=[accepted[i] for i in keep]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('wb') as f:
        np.savez_compressed(f,X=matrix,rows_json=json.dumps(accepted,ensure_ascii=False),encoder_json=json.dumps(config))
    json_write(args.output.with_suffix('.audit.json'),{'input':len(rows),'kept':len(accepted),'errors':issues,
        'duplicates_removed':len(features)-len(keep),'encoder':config,
        'duration_seconds':{'min':min(r['seconds'] for r in accepted),'max':max(r['seconds'] for r in accepted),
            'at_least_8_seconds':sum(r['seconds']>=8 for r in accepted)},
        'note':'Short original recordings are retained; a 10-second test is not implied.'})
    logging.info('Características: %s, shape=%s',args.output,matrix.shape)


def load_features(path):
    with np.load(path,allow_pickle=False) as data:
        X=data['X'].astype(np.float32);rows=json.loads(str(data['rows_json']));encoder=json.loads(str(data['encoder_json']))
    if X.ndim!=2 or len(X)!=len(rows) or not np.isfinite(X).all():raise ValueError('Características inválidas')
    validate_speaker_labels(rows);assign_groups(rows)
    return X,rows,encoder


def patient_weights(rows,balance_classes=False):
    counts=collections.Counter(r['speaker'] for r in rows)
    w=np.array([1/counts[r['speaker']] for r in rows],dtype=float)
    if balance_classes:
        subjects={r['speaker']:r['y'] for r in rows};classes=collections.Counter(subjects.values())
        if set(classes)!={0,1}:raise ValueError('El entrenamiento necesita ambas clases')
        w*=np.array([len(subjects)/(2*classes[r['y']]) for r in rows])
    return w


def folds(rows,requested,seed):
    groups=sorted({r['group'] for r in rows});labels=[]
    for group in groups:
        values={r['y'] for r in rows if r['group']==group}
        if len(values)!=1:raise ValueError('Grupo con etiquetas inconsistentes')
        labels.append(next(iter(values)))
    counts=collections.Counter(labels)
    n=min(requested,min(counts.get(0,0),counts.get(1,0)))
    if n<2:raise ValueError('No hay suficientes grupos independientes de ambas clases para validación agrupada')
    group_array=np.array([r['group'] for r in rows])
    splitter=StratifiedKFold(n_splits=n,shuffle=True,random_state=seed)
    for train,test in splitter.split(groups,labels):
        train_groups={groups[i] for i in train};test_groups={groups[i] for i in test}
        a=np.flatnonzero(np.isin(group_array,list(train_groups)));b=np.flatnonzero(np.isin(group_array,list(test_groups)))
        if train_groups&test_groups:raise RuntimeError('Fuga interna')
        yield a,b


def fit_classifier(X,rows,C,seed=42):
    weights=patient_weights(rows,True)
    scaler=StandardScaler().fit(X,sample_weight=weights)
    classifier=LogisticRegression(C=float(C),solver='lbfgs',max_iter=2000,random_state=seed)
    classifier.fit(scaler.transform(X),np.array([r['y'] for r in rows]),sample_weight=weights)
    if np.any(classifier.n_iter_>=2000):raise ValueError('Clasificador no convergió')
    return {'scaler':scaler,'classifier':classifier}


def score(model,X):return model['classifier'].predict_proba(model['scaler'].transform(X))[:,1]


def choose_threshold(y,p,weights,target=.9):
    if not 0<target<=1:raise ValueError('Sensibilidad objetivo fuera de rango')
    fpr,tpr,thresholds=roc_curve(y,p,sample_weight=weights,drop_intermediate=False)
    valid=[i for i,t in enumerate(thresholds) if np.isfinite(t) and tpr[i]>=target-1e-12]
    if not valid:raise ValueError('No se puede elegir un umbral')
    i=max(valid,key=lambda i:(1-fpr[i],thresholds[i]))
    return float(thresholds[i])


def select_model(X,rows,C_values,inner_folds,seed,target):
    splits=list(folds(rows,inner_folds,seed));y=np.array([r['y'] for r in rows]);weights=patient_weights(rows)
    candidates=[]
    for C in C_values:
        p=np.full(len(rows),np.nan)
        for a,b in splits:
            model=fit_classifier(X[a],[rows[i] for i in a],C,seed)
            p[b]=score(model,X[b])
        if not np.isfinite(p).all():raise RuntimeError('Predicciones OOF incompletas')
        auc=roc_auc_score(y,p,sample_weight=weights)
        candidates.append((float(auc),-float(C),p,float(C)))
    auc,_,p,C=max(candidates,key=lambda x:(x[0],x[1]))
    threshold=choose_threshold(y,p,weights,target)
    return C,threshold,{'C':C,'inner_oof_auc':auc,'threshold':threshold,
        'threshold_selection':'Max specificity at requested sensitivity on inner OOF, recording-level patient-weighted',
        'inner_folds':len(splits)}


def metrics(y,p,pred,weights=None):
    y=np.asarray(y);p=np.asarray(p);pred=np.asarray(pred)
    cm=confusion_matrix(y,pred,labels=[0,1],sample_weight=weights);tn,fp,fn,tp=cm.ravel()
    sensitivity=float(tp/(tp+fn)) if tp+fn else None
    specificity=float(tn/(tn+fp)) if tn+fp else None
    return {'sensitivity':sensitivity,'specificity':specificity,
        'balanced_accuracy':(sensitivity+specificity)/2 if sensitivity is not None and specificity is not None else None,
        'accuracy':float(accuracy_score(y,pred,sample_weight=weights)),
        'macro_f1':float(f1_score(y,pred,labels=[0,1],average='macro',sample_weight=weights,zero_division=0)),
        'roc_auc':float(roc_auc_score(y,p,sample_weight=weights)) if len(set(y))==2 else None,
        'brier':float(brier_score_loss(y,p,sample_weight=weights)),
        'confusion_matrix_0_1':cm.tolist()}


def bootstrap_ci(rows,p,pred,n=300,seed=42):
    groups=sorted({r['group'] for r in rows});index={g:i for i,g in enumerate(groups)}
    gi=np.array([index[r['group']] for r in rows]);base=patient_weights(rows);y=np.array([r['y'] for r in rows])
    rng=np.random.default_rng(seed);values=collections.defaultdict(list)
    for _ in range(n):
        frequencies=np.bincount(rng.integers(0,len(groups),size=len(groups)),minlength=len(groups))
        w=base*frequencies[gi];mask=w>0
        result=metrics(y[mask],p[mask],pred[mask],w[mask])
        for key in ('sensitivity','specificity','balanced_accuracy','roc_auc'):
            if result[key] is not None:values[key].append(result[key])
    return {k:{'low':float(np.quantile(v,.025)),'high':float(np.quantile(v,.975)),'valid_resamples':len(v)} for k,v in values.items()}


def evaluation(rows,p,pred,thresholds,bootstrap=300,seed=42):
    y=np.array([r['y'] for r in rows]);weights=patient_weights(rows)
    result={'recordings':len(rows),'speakers':len({r['speaker'] for r in rows}),'independent_groups':len({r['group'] for r in rows}),
        'primary_recording_metrics_patient_weighted':metrics(y,p,pred,weights),
        'unweighted_recording_metrics':metrics(y,p,pred),'subgroups':{}}
    if bootstrap:result['cluster_bootstrap_95ci']=bootstrap_ci(rows,p,pred,bootstrap,seed)
    for field in ('corpus','language'):
        for value in sorted({r[field] for r in rows}):
            ix=np.array([i for i,r in enumerate(rows) if r[field]==value]);subset=[rows[i] for i in ix]
            result['subgroups'][field+':'+value]={'recordings':len(ix),**metrics(y[ix],p[ix],pred[ix],patient_weights(subset))}
    for name,check in [('2_to_8s',lambda r:r['seconds']<8),('8_to_10s',lambda r:r['seconds']>=8)]:
        ix=np.array([i for i,r in enumerate(rows) if check(r)],dtype=int)
        if len(ix):result['subgroups'][name]={'recordings':len(ix),**metrics(y[ix],p[ix],pred[ix],patient_weights([rows[i] for i in ix]))}
    sy=[];sp=[];sb=[]
    for speaker in sorted({r['speaker'] for r in rows}):
        ix=[i for i,r in enumerate(rows) if r['speaker']==speaker]
        sy.append(rows[ix[0]]['y']);sp.append(float(np.mean(p[ix])));sb.append(int(sp[-1]>=np.mean(thresholds[ix])))
    result['secondary_speaker_aggregation']=metrics(np.array(sy),np.array(sp),np.array(sb))
    result['secondary_speaker_aggregation_note']='Averages multiple recordings; not a single 10-second trial.'
    return result


def train(args):
    if args.output.exists():raise ValueError('La carpeta de entrenamiento ya existe; use otra salida')
    X,rows,encoder=load_features(args.features)
    unknown_corpora=set(args.holdout_corpus or [])-{r['corpus'] for r in rows}
    if unknown_corpora:raise ValueError('Corpus de test solicitado ausente: '+', '.join(sorted(unknown_corpora)))
    holdout=np.array([r['split']=='test' or r['corpus'] in (args.holdout_corpus or []) for r in rows])
    dev=np.flatnonzero(~holdout);test=np.flatnonzero(holdout)
    development=[rows[i] for i in dev];Xdev=X[dev]
    if not len(dev):raise ValueError('No hay datos de desarrollo')
    if {rows[i]['group'] for i in dev}&{rows[i]['group'] for i in test}:raise ValueError('Grupo compartido entre desarrollo y test')
    counts=collections.Counter({r['group']:r['y'] for r in development}.values())
    if min(counts.get(0,0),counts.get(1,0))<3:raise ValueError('Se necesitan al menos 3 grupos independientes por clase para CV anidada')
    outer=list(folds(development,args.folds,args.seed));prob=np.full(len(dev),np.nan);pred=np.full(len(dev),-1);thresholds=np.full(len(dev),np.nan)
    choices=[]
    for number,(a,b) in enumerate(outer,1):
        inner_rows=[development[i] for i in a]
        C,threshold,selection=select_model(Xdev[a],inner_rows,args.C,args.inner_folds,args.seed+number,args.target_sensitivity)
        classifier=fit_classifier(Xdev[a],inner_rows,C,args.seed)
        prob[b]=score(classifier,Xdev[b]);thresholds[b]=threshold;pred[b]=(prob[b]>=threshold).astype(int)
        choices.append(dict(fold=number,**selection,test_groups=sorted({development[i]['group'] for i in b})))
        logging.info('Fold %d/%d: C=%s umbral=%.3f',number,len(outer),C,threshold)
    nested=evaluation(development,prob,pred,thresholds,args.bootstrap,args.seed)
    C,threshold,selection=select_model(Xdev,development,args.C,args.inner_folds,args.seed,args.target_sensitivity)
    classifier=fit_classifier(Xdev,development,C,args.seed)
    artifact=dict(version=VERSION,**classifier,encoder=encoder,threshold=threshold,selection=selection,
        training_languages=sorted({r['language'] for r in development}),training_corpora=sorted({r['corpus'] for r in development}),
        training_speakers=sorted({r['speaker'] for r in development}),training_groups=sorted({r['group'] for r in development}),
        features_sha256=sha_file(args.features),clinical_validation=False)
    report={'version':VERSION,'method':'Frozen SSL layer + temporal pooling + regularized logistic regression',
        'encoder':encoder,'outer_folds':choices,'nested_cv':nested,'final_model_selection':selection,
        'target_sensitivity':args.target_sensitivity,'target_sensitivity_note':'An inner-validation selection objective, not a guaranteed external sensitivity.',
        'training_corpora':artifact['training_corpora'],'training_languages':artifact['training_languages'],
        'holdout_corpora_requested':args.holdout_corpus or [],
        'score_calibration':'Not clinically calibrated; class-balanced training changes the class prior.',
        'test_samples_used_in_training_or_selection':0}
    if len(test):
        ptest=score(classifier,X[test]);tt=np.full(len(test),threshold)
        report['heldout_test']=evaluation([rows[i] for i in test],ptest,(ptest>=threshold).astype(int),tt,args.bootstrap,args.seed)
    args.output.mkdir(parents=True)
    joblib.dump(artifact,args.output/'model.joblib')
    json_write(args.output/'evaluation.json',report)
    with (args.output/'nested_predictions.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['id','speaker','corpus','language','seconds','y','score','threshold','prediction']);writer.writeheader()
        for i,r in enumerate(development):writer.writerow({**{k:r[k] for k in ['id','speaker','corpus','language','seconds','y']},'score':prob[i],'threshold':thresholds[i],'prediction':pred[i]})
    logging.info('Modelo guardado en %s. Métricas en evaluation.json',args.output)
    return report


def predict(args):
    start=time.perf_counter();artifact=joblib.load(args.model)
    config=artifact['encoder'];audio,quality=decode_audio(args.audio,config['channel'])
    window,crop_start=crop_audio(audio,config['window_seconds'],config['min_seconds'])
    encoder=Encoder(config,args.device);vector=encoder.embed(window)
    probability=float(score(artifact,vector[None,:])[0]);threshold=float(artifact['threshold'])
    warnings=[]
    if args.language not in artifact['training_languages']:warnings.append('El idioma no está representado en el entrenamiento; transferencia sin validar.')
    if len(window)/16000<8:warnings.append('La muestra contiene menos de 8 segundos; no equivale a evaluar una muestra de 10 segundos.')
    if quality['clipped_fraction']>.01:warnings.append('Posible saturación; revise o repita la grabación.')
    warnings.append('Prototipo de investigación: score no calibrado como probabilidad clínica; no se ha validado en pacientes de NeurEYE.')
    result={'model_class':int(probability>=threshold),'class_name':'dysarthric' if probability>=threshold else 'control',
        'score':probability,'threshold':threshold,'score_is_clinical_probability':False,
        'seconds_analyzed':len(window)/16000,'crop_start_seconds':crop_start,'language_reported':args.language,
        'training_languages':artifact['training_languages'],'quality':quality,'warnings':warnings,
        'elapsed_seconds_including_model_load':time.perf_counter()-start,'clinical_validation':False}
    if args.output:json_write(args.output,result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--manifest',type=Path,required=True);p.add_argument('--audio-root',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--max-per-speaker',type=int,default=0);p.add_argument('--seed',type=int,default=42)
    p=sub.add_parser('extract');p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--cache',type=Path,default=Path('work/cache'));p.add_argument('--model-id',default=DEFAULT_MODEL);p.add_argument('--revision');p.add_argument('--layer',type=int,default=12);p.add_argument('--pooling',choices=['mean','meanstd'],default='meanstd');p.add_argument('--window-seconds',type=float,default=10);p.add_argument('--min-seconds',type=float,default=2);p.add_argument('--channel',type=int,default=0);p.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto')
    p=sub.add_parser('train');p.add_argument('--features',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3);p.add_argument('--C',type=float,nargs='+',default=[.01,.1,1.]);p.add_argument('--target-sensitivity',type=float,default=.9);p.add_argument('--bootstrap',type=int,default=300);p.add_argument('--holdout-corpus',nargs='+');p.add_argument('--seed',type=int,default=42)
    p=sub.add_parser('predict');p.add_argument('--model',type=Path,required=True);p.add_argument('--audio',type=Path,required=True);p.add_argument('--language',default='es');p.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto');p.add_argument('--output',type=Path)
    args=parser.parse_args(argv);logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    try:
        if args.command=='train' and (args.folds<2 or args.inner_folds<2 or args.bootstrap<0 or any(c<=0 or not math.isfinite(c) for c in args.C)):raise ValueError('Parámetros de validación inválidos')
        if args.command=='extract' and not 0<args.min_seconds<=args.window_seconds<=30:raise ValueError('Requiere 0<min_seconds<=window_seconds<=30')
        if args.command=='prepare' and args.max_per_speaker<0:raise ValueError('max-per-speaker debe ser >=0')
        globals()[args.command](args)
    except Exception as e:logging.error('%s',e);return 1
    return 0


if __name__=='__main__':sys.exit(main())
