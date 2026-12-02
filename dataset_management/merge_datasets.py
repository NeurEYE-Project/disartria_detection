#!/usr/bin/env python3
"""Unificación local de corpus para NeurEYE. Python >=3.10 + FFmpeg.

No necesita paquetes Python externos. Consulte README.md antes de ejecutar.
"""
from __future__ import annotations
import argparse
import base64
import collections
import concurrent.futures
import csv
import hashlib
import io
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave
import zipfile

VERSION = '1.0.0'
AUDIO_EXTS = {'.wav', '.flac', '.mp3', '.m4a', '.ogg', '.opus', '.aiff', '.aif'}
TORGO_SPEAKERS = {'F01','F03','F04','M01','M02','M03','M04','M05','FC01','FC02','FC03','MC01','MC02','MC03','MC04'}
KAGGLE = {
 'torgo_pranay':'pranaykoppula/torgo-audio',
 'torgo_pooja':'poojag718/dysarthria-and-nondysarthria-speech-dataset',
 'torgo_hungund':'iamhungundji/dysarthria-detection',
 'parkinson_tabular':'debasisdotcom/parkinson-disease-detection',
}
INTELL = {'Low':1,'Medium/Low':2,'Medium':3,'High/Medium':4,'High':5}
FIELDS = '''sample_id original_corpus distribution source_version source_sample_id source_path
 audio_path audio_status global_speaker_id speaker_id session_id recording_group_id
 language task_type microphone cohort etiology sex prompt_text transcript original_split split
 dysarthria_label label_basis label_scope clinical_severity severity_scale intelligibility_raw
 intelligibility_scale intelligibility_value eligible_binary eligible_severity eligible_intelligibility
 canonical_sample_id duplicate_group_id is_duplicate split_group_id
 file_sha256 pcm_sha256 sample_rate_original channels_original channel_selected duration_s
 quality_flags source_url license_original metadata_original'''.split()


def digest(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def json_text(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def read_table(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        sample = f.read(8192); f.seek(0)
        try: delimiter = csv.Sniffer().sniff(sample, delimiters=',;\t').delimiter
        except csv.Error: delimiter = '\t' if Path(path).suffix.lower()=='.tsv' else ','
        reader = csv.DictReader(f, delimiter=delimiter)
        if not reader.fieldnames: raise ValueError(f'Tabla sin cabecera: {path}')
        return list(reader)


def write_csv(path, rows, fields):
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader()
        for r in rows:
            w.writerow({k: json_text(v) if isinstance(v,(dict,list)) else '' if v is None else v for k,v in r.items()})


def audio_files(root):
    return sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in AUDIO_EXTS and not p.name.startswith('._'))


class Index:
    def __init__(self, root):
        self.root = root.resolve()
        self.files = audio_files(self.root)
        self.names = collections.defaultdict(list)
        self.stems = collections.defaultdict(list)
        for p in self.files:
            self.names[p.name.lower()].append(p)
            self.stems[p.stem.lower()].append(p)

    def resolve(self, name, parent=None):
        """No elige arbitrariamente entre dos basenames iguales."""
        name = str(name or '').replace('\\','/')
        if not name: return None
        path = Path(name)
        candidates = [path, self.root/path]
        if parent: candidates.insert(0, Path(parent)/path)
        for p in candidates:
            if p.is_file() and p.resolve().is_relative_to(self.root): return p.resolve()
        matches = self.names.get(path.name.lower(), [])
        if len(matches)==1: return matches[0]
        # Rutas Kaggle antiguas: solo sufijos inequívocos, nunca el primer resultado.
        parts = path.parts
        for n in range(min(len(parts),8),1,-1):
            suffix = '/'.join(parts[-n:]).lower()
            found = [p for p in matches if p.as_posix().lower().endswith('/'+suffix)]
            if len(found)==1: return found[0]
        return None

    def by_stem(self, stem):
        matches=self.stems.get(stem.lower(),[])
        return matches[0] if len(matches)==1 else None


def base_row(source, path, native_id, speaker=None):
    corpus=source['corpus']; sid=str(speaker) if speaker is not None else None
    row={k:None for k in FIELDS}
    row.update(sample_id=digest(source['name']+'|'+str(native_id)+'|'+str(path))[:24],
        original_corpus=corpus, distribution=source['name'], source_version=source.get('version','local-unspecified'),
        source_sample_id=str(native_id), source_path=str(path) if path else None,
        speaker_id=sid, global_speaker_id=f'{corpus}:{sid}' if sid else None,
        language=source.get('language'), license_original=source.get('license'),
        audio_status='pending' if path else 'missing', quality_flags=[],
        metadata_original={}, eligible_binary=False, eligible_severity=False, eligible_intelligibility=False)
    row['_channel']=source.get('channel',0)
    row['_priority']=source.get('priority',10)
    return row


def torgo_identity(path):
    s=path.as_posix()
    # Incluye los nombres renombrados de Pranay y Hungund y la jerarquía original/Pooja.
    m=re.search(r'(?<![A-Za-z0-9])([FM]C?\d{2})(?=S\d|_|/|$)',s,re.I)
    if not m or m[1].upper() not in TORGO_SPEAKERS: return None
    speaker=m[1].upper()
    session=re.search(r'(?:Session|'+re.escape(speaker)+r'S)(\d+)',s,re.I)
    utterance=re.search(r'(\d+)(?:\.wavTMP)?\.(?:wav|flac)$',path.name,re.I)
    if not utterance: return None
    mic='array' if 'arraymic' in s.lower() else 'head' if 'headmic' in s.lower() else None
    return speaker, str(int(session[1])) if session else None, str(int(utterance[1])), mic


def torgo(source, index, issue):
    metadata={}
    for name in ('data_with_path.csv','data.csv'):
        for table in sorted(index.root.rglob(name)):
            for line in read_table(table):
                raw=line.get('Wav_path') or line.get('filename')
                if not raw: continue
                path=index.resolve(raw,table.parent)
                if path is None:
                    issue(source['name'],'missing_csv_audio',raw,'Ruta CSV ausente o ambigua'); continue
                metadata[path]=line
    rows=[]
    for path in index.files:
        ident=torgo_identity(path)
        if not ident:
            issue(source['name'],'unparsed_torgo_name',str(path),'No se inventa identidad'); continue
        speaker,session,utt,mic=ident
        r=base_row(source,path,f'{speaker}:session={session}:utt={utt}:mic={mic}:{path.relative_to(index.root)}',speaker)
        r.update(session_id=session,microphone=mic,language='en',sex='female' if speaker.startswith('F') else 'male',
            dysarthria_label=0 if 'C' in speaker else 1,label_basis='TORGO cohort assignment',label_scope='speaker',
            cohort='control' if 'C' in speaker else 'dysarthria',task_type='unknown')
        if session: r['recording_group_id']=f'TORGO:{speaker}:S{session}:U{utt}'
        else: r['quality_flags'].append('session_unknown')
        line=metadata.get(path,{})
        raw_label=line.get('Is_dysarthria',line.get('is_dysarthria'))
        if raw_label not in (None,''):
            try:
                if binary_label(raw_label)!=r['dysarthria_label']:
                    r['quality_flags'].append('label_conflict'); r['dysarthria_label']=None
                    issue(source['name'],'label_conflict',str(path),'CSV discrepa del código del hablante')
            except ValueError:
                r['quality_flags'].append('label_conflict');r['dysarthria_label']=None
                issue(source['name'],'invalid_label',str(path),str(raw_label))
        r['prompt_text']=line.get('Prompts') or None
        # Los prompts son estímulos, no transcripciones de lo que se dijo realmente.
        if not r['prompt_text']:
            for directory in ('prompts','Txt','txt'):
                trial=path.parent.parent/directory/(re.search(r'(\d+)(?:\.wavTMP)?\.\w+$',path.name)[1]+'.txt')
                if trial.is_file():
                    r['prompt_text']=trial.read_text(encoding='utf-8',errors='replace').strip(); break
        if r['prompt_text']=='xxx': r['quality_flags'].append('unusable_prompt')
        r['metadata_original']=line; rows.append(r)
    return rows


def sdiverse(source,index,issue):
    table=index.root/source.get('metadata','data/s-diverse.tsv')
    if not table.is_file(): raise ValueError(f'Falta TSV S-DiverSe: {table}')
    rows=[]; seen=set()
    for line in read_table(table):
        if not {'Speaker_ID','Sample_ID','Disease','Intelligibility'} <= line.keys():
            raise ValueError('TSV S-DiverSe: faltan columnas requeridas')
        native=line['Sample_ID'].strip()
        if not native or native in seen: raise ValueError(f'Sample_ID vacío o repetido en S-DiverSe: {native}')
        seen.add(native);path=index.by_stem(native)
        if path is None: issue(source['name'],'missing_audio',native,'Segmento no descargado o basename ambiguo')
        r=base_row(source,path,native,line['Speaker_ID'])
        r.update(language='es',etiology=line['Disease'],sex=line.get('Sex'),
            transcript=line.get('Transcription'),source_url=line.get('Source'),task_type='spontaneous',
            recording_group_id='S_DIVERSE:'+native,intelligibility_raw=line['Intelligibility'],
            intelligibility_value=INTELL.get(line['Intelligibility']),intelligibility_scale='S-DiverSe ordinal 1=low,5=high',
            label_basis='No clinical dysarthria label supplied', metadata_original=line)
        rows.append(r)
    return rows


def neurovoz(source,index,issue):
    meta=collections.defaultdict(list)
    for table in sorted(index.root.rglob('metadata*.csv')):
        for line in read_table(table):
            name=line.get('Audio') or line.get('audio')
            if name: meta[Path(name.replace('\\','/')).name.lower()].append(line)
    rows=[]
    for path in index.files:
        m=re.fullmatch(r'(HC|PD)_(.+)_(\d+)',path.stem,re.I)
        if not m:
            issue(source['name'],'unparsed_neurovoz_name',str(path),'Use formato HC/PD_TAREA_ID.wav o importador CSV');continue
        cohort,task,speaker=m[1].upper(),m[2],str(int(m[3]))
        r=base_row(source,path,path.stem,speaker)
        task_lower=task.lower()
        kind='spontaneous' if task_lower=='espontanea' else 'vowel' if re.fullmatch('[aeiou][0-9]+',task_lower) else 'unknown'
        r.update(language='es',cohort=cohort,etiology='Parkinson' if cohort=='PD' else None,
            task_type=kind,recording_group_id=f'NEUROVOZ:{path.stem}',label_basis='HC/PD cohort only; dysarthria unverified')
        matches=meta.get(path.name.lower(),[])
        if len(matches)==1:r['metadata_original']=matches[0]
        elif len(matches)>1:
            r['quality_flags'].append('metadata_ambiguous');r['metadata_original']={'candidates':matches}
            issue(source['name'],'metadata_ambiguous',str(path),'Varias filas de metadatos para el mismo nombre')
        r['metadata_original'].update({'filename_cohort':cohort,'filename_task':task})
        txt=path.with_suffix('.txt')
        if txt.is_file():r['transcript']=txt.read_text(encoding='utf-8',errors='replace').strip()
        rows.append(r)
    return rows


def norm_split(s):
    v=str(s or '').lower()
    return {'train':'train','dev':'validation','valid':'validation','validation':'validation',
        'test':'test','test1':'test','test2':'test'}.get(v)


def path_split(path):
    vals={norm_split(p) for p in path.parts if norm_split(p)}
    if len(vals)>1:raise ValueError(f'Ruta con varias particiones originales: {path}')
    return next(iter(vals),None)


def sap(source,index,issue):
    rows=[];covered=set(); recognized=0
    for table in sorted(index.root.rglob('*.json')):
        with table.open(encoding='utf-8-sig') as f: data=json.load(f)
        if not isinstance(data,dict) or not isinstance(data.get('Files'),list):continue
        recognized+=1
        speaker=str(data.get('Contributor ID') or data.get('ContributorId') or table.stem).lower()
        for line in data['Files']:
            if not isinstance(line,dict) or not line.get('Filename'):
                issue(source['name'],'sap_bad_file_entry',str(table),'Falta Filename');continue
            native=Path(line['Filename'].replace('\\','/')).stem
            path=index.resolve(line['Filename'],table.parent)
            if path:covered.add(path)
            else:issue(source['name'],'missing_audio',native,'SAP JSON apunta a audio ausente o ambiguo')
            r=base_row(source,path,native,speaker)
            prompt=line.get('Prompt') or {}
            if not isinstance(prompt,dict):prompt={'raw':prompt}
            category=str(prompt.get('Category Description',''))
            r.update(language=source.get('language','en'),etiology=data.get('Etiology'),
                prompt_text=prompt.get('Prompt Text'),transcript=prompt.get('Transcript'),
                task_type='spontaneous' if 'spontaneous' in category.lower() else 'unknown',
                original_split=path_split(table.relative_to(index.root)),recording_group_id='SAP:'+native,
                label_basis='SAP etiology/ratings retained; no binary clinical mapping')
            # Conserva anotaciones y consentimientos sin inventar un significado clínico común.
            r['metadata_original']={'speaker_metadata':{k:v for k,v in data.items() if k!='Files'},'file_metadata':line}
            rows.append(r)
    # Hace visibles los audios con metadatos ausentes; no los introduce en entrenamiento.
    for path in index.files:
        if path in covered:continue
        match=re.match(r'^([0-9a-f]{8}-[0-9a-f-]{27})_',path.stem,re.I)
        speaker=match[1].lower() if match else None
        r=base_row(source,path,path.stem,speaker)
        r.update(language=source.get('language','en'),original_split=path_split(path.relative_to(index.root)))
        r['quality_flags'].append('metadata_missing');rows.append(r)
        issue(source['name'],'sap_audio_without_metadata',str(path),'Conservado sin etiqueta')
    if not recognized:issue(source['name'],'sap_schema_not_recognized',str(index.root),'No hay JSON con Files[].Filename; use importador CSV')
    return rows


def generic_csv(source,index,issue):
    """Escape documentado para releases que cambien su esquema, con columnas explícitas."""
    rows=[]
    for line in read_table(index.root/source['metadata']):
        if not {'audio_path','speaker_id','sample_id'}<=line.keys():raise ValueError('CSV genérico requiere audio_path,speaker_id,sample_id')
        path=index.resolve(line['audio_path'])
        r=base_row(source,path,line['sample_id'],line['speaker_id'] or None)
        for k in ('etiology','language','task_type','session_id','transcript','prompt_text','intelligibility_raw','intelligibility_scale','clinical_severity','severity_scale','label_scope','label_basis'):
            if line.get(k):r[k]=line[k]
        r['original_split']=norm_split(line.get('original_split'))
        if line.get('dysarthria_label','').strip():
            if not line.get('label_basis'):raise ValueError('Una etiqueta explícita requiere label_basis')
            r['dysarthria_label']=binary_label(line['dysarthria_label']);r['label_scope']=line.get('label_scope') or 'recording'
        r['metadata_original']=line;rows.append(r)
        if not path:issue(source['name'],'missing_audio',line['audio_path'],'CSV genérico: audio ausente/ambiguo')
    return rows


def binary_label(v):
    token=str(v).strip().lower()
    if token in {'0','no','false','non_dysarthria','non-dysarthria'}:return 0
    if token in {'1','yes','true','dysarthria'}:return 1
    raise ValueError(f'Etiqueta binaria inválida: {v!r}')


def annotations(rows,path):
    if not path:return
    data=read_table(path);lookup=collections.defaultdict(list)
    for r in rows:lookup[(r['original_corpus'],r['speaker_id'])].append(r)
    applied={}
    for line in data:
        if not {'original_corpus','speaker_id','dysarthria_label','label_basis'}<=line.keys():
            raise ValueError('annotations.csv: faltan columnas requeridas')
        if not line['label_basis'].strip():raise ValueError('annotations.csv: label_basis no puede estar vacío')
        matches=lookup.get((line['original_corpus'],line['speaker_id']),[])
        native=line.get('source_sample_id','').strip()
        if native:matches=[r for r in matches if r['source_sample_id']==native]
        if not matches:raise ValueError(f'Anotación sin coincidencias: {line}')
        update={k:line[k] for k in ('clinical_severity','severity_scale','intelligibility_raw','intelligibility_scale') if line.get(k)}
        if line['dysarthria_label'].strip():update['dysarthria_label']=binary_label(line['dysarthria_label'])
        if update.get('clinical_severity') and not update.get('severity_scale'):raise ValueError('Gravedad requiere severity_scale')
        for r in matches:
            # Las anotaciones específicas pueden refinar las de hablante; contradicciones del mismo alcance fallan.
            scope='recording' if native else 'speaker'
            key=(r['sample_id'],scope)
            if key in applied and applied[key][0]!=update:raise ValueError('Anotaciones contradictorias para la misma muestra/alcance')
            applied[key]=(update,line['label_basis'])
    # Aplicación por orden de alcance, independiente del orden de las filas.
    for r in rows:
        for scope in ('speaker','recording'):
            match=applied.get((r['sample_id'],scope))
            if match is not None:
                update,basis=match
                r.update(update)
                r.update(label_basis=basis,label_scope=scope)
                r['quality_flags']=[x for x in r['quality_flags'] if x!='label_conflict']


def hash_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def atomic_wav(target,pcm,rate):
    target.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.audio_',suffix='.wav',dir=target.parent);os.close(fd)
    try:
        with wave.open(name,'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(rate);w.writeframes(pcm)
        # Contenido por hash: os.replace concurrente escribe exactamente los mismos bytes.
        os.replace(name,target)
    finally:
        if os.path.exists(name):os.unlink(name)


def process_audio(row,out,rate,max_seconds,timeout):
    if not row['source_path']:return row
    path=Path(row['source_path'])
    try:
        probe=subprocess.run(['ffprobe','-v','error','-select_streams','a:0','-show_entries','stream=sample_rate,channels,duration:format=duration','-of','json',str(path)],capture_output=True,text=True,check=True,timeout=timeout)
        info=json.loads(probe.stdout);stream=info['streams'][0]
        rate_original=int(stream['sample_rate']);channels=int(stream['channels'])
        duration=float(stream.get('duration') or info.get('format',{}).get('duration') or 0)
        if duration>max_seconds:raise ValueError(f'Duración {duration:.1f}s supera máximo {max_seconds}s')
        channel=row['_channel']
        if not isinstance(channel,int) or channel<0 or channel>=channels:raise ValueError(f'Canal {channel} fuera de rango (canales={channels})')
        # -t limita memoria incluso si el contenedor no declara duración. Nunca trunca silenciosamente.
        result=subprocess.run(['ffmpeg','-v','error','-nostdin','-i',str(path),'-map','0:a:0','-vn',
            '-af',f'pan=mono|c0=c{channel}','-ar',str(rate),'-t',str(max_seconds+1),'-c:a','pcm_s16le','-f','s16le','pipe:1'],capture_output=True,check=True,timeout=timeout)
        pcm=result.stdout
        seconds=len(pcm)/(2*rate)
        if seconds>max_seconds:raise ValueError('Audio supera máximo; no se guarda un recorte parcial')
        if len(pcm)<2:raise ValueError('Audio vacío')
        # No normaliza volumen, no elimina pausas ni ruido.
        if not any(pcm):
            row['quality_flags'].append('all_zero_audio')
            raise ValueError('Señal completamente cero; se registra sin incorporarla al audio utilizable')
        pcm_hash=hashlib.sha256(f'pcm_s16le:mono:{rate}:'.encode()+pcm).hexdigest()
        rel=Path('audio')/pcm_hash[:2]/(pcm_hash+'.wav');target=out/rel
        if not target.exists():atomic_wav(target,pcm,rate)
        row.update(audio_path=rel.as_posix(),audio_status='ready',file_sha256=hash_file(path),
            pcm_sha256=pcm_hash,sample_rate_original=rate_original,channels_original=channels,
            channel_selected=channel,duration_s=seconds)
        if channels>1:row['quality_flags'].append('multichannel_selected_one')
    except (OSError,ValueError,KeyError,IndexError,subprocess.SubprocessError) as e:
        row.update(audio_status='error',audio_path=None)
        message=e.stderr.decode(errors='replace') if isinstance(getattr(e,'stderr',None),bytes) else str(e)
        row['_error']=message[-1000:]
    return row


class UnionFind:
    def __init__(self,n):self.parent=list(range(n))
    def find(self,a):
        while self.parent[a]!=a:self.parent[a]=self.parent[self.parent[a]];a=self.parent[a]
        return a
    def union(self,a,b):self.parent[self.find(a)]=self.find(b)


def row_rank(r):
    return (r['dysarthria_label'] is None, r['clinical_severity'] is None, r['_priority'], {'head':0,'array':1}.get(r['microphone'],2),r['sample_id'])


def finalize(rows,seed,fractions,issue):
    # Identidades de hablante y hashes unen componentes ANTES de crear las particiones.
    uf=UnionFind(len(rows));seen={}
    for i,r in enumerate(rows):
        for kind,key in [('speaker',r['global_speaker_id']),('pcm',r['pcm_sha256']),('file',r['file_sha256'])]:
            if not key:continue
            token=(kind,key)
            if token in seen:uf.union(i,seen[token])
            else:seen[token]=i
    groups=collections.defaultdict(list)
    for i,r in enumerate(rows):groups[uf.find(i)].append(r)
    pending=collections.defaultdict(list)
    blocked={'label_conflict','all_zero_audio','unusable_prompt','split_conflict','duplicate_label_conflict','speaker_label_conflict'}
    # Una etiqueta por hablante contradictoria se cuarentena, incluso si los audios difieren.
    speaker_labels=collections.defaultdict(set)
    for r in rows:
        if r['global_speaker_id'] and r['label_scope']=='speaker' and r['dysarthria_label'] is not None:
            speaker_labels[r['global_speaker_id']].add(r['dysarthria_label'])
    bad_speakers={s for s,labs in speaker_labels.items() if len(labs)>1}
    for group in groups.values():
        identities=sorted({r['global_speaker_id'] for r in group if r['global_speaker_id']})
        group_id=digest('|'.join(identities or sorted(r['sample_id'] for r in group)))[:24]
        splits={r['original_split'] for r in group if r['original_split']}
        for r in group:
            r['split_group_id']=group_id
            if r['global_speaker_id'] in bad_speakers:r['quality_flags'].append('speaker_label_conflict')
        if len(splits)>1:
            for r in group:r['split']='quarantine';r['quality_flags'].append('split_conflict')
            issue('ALL','split_conflict',group_id,'Un mismo hablante/audio aparece en varias particiones oficiales')
        elif splits:
            for r in group:r['split']=next(iter(splits))
        elif not identities:
            for r in group:r['split']='unassigned'
        else:
            corpus='+'.join(sorted({r['original_corpus'] for r in group}))
            labels=sorted({r['dysarthria_label'] for r in group if r['dysarthria_label'] is not None})
            pending[(corpus,str(labels))].append((group_id,group))
    # Reparto por grupos y estrato. Con >=3 grupos permite al menos uno por partición solicitada.
    for entries in pending.values():
        entries.sort(key=lambda x:digest(str(seed)+'|'+x[0]));n=len(entries)
        nv=round(n*fractions[1]);nt=round(n*fractions[2])
        if n>=3:
            if fractions[1]>0:nv=max(1,nv)
            if fractions[2]>0:nt=max(1,nt)
        while nv+nt>=n and nv+nt>0:
            if nt>=nv and nt>0:nt-=1
            elif nv>0:nv-=1
        for k,(_,group) in enumerate(entries):
            split='validation' if k<nv else 'test' if k<nv+nt else 'train'
            for r in group:r['split']=split
    hashes=collections.defaultdict(list)
    for r in rows:
        if r['audio_status']=='ready':hashes[r['pcm_sha256']].append(r)
    canonical=[]
    for h,group in hashes.items():
        known={r['dysarthria_label'] for r in group if r['dysarthria_label'] is not None}
        if len(known)>1:
            for r in group:r['quality_flags'].append('duplicate_label_conflict')
            issue('ALL','duplicate_label_conflict',h,'Misma señal con etiquetas opuestas; excluida de entrenamiento')
        severity_values={(str(r['clinical_severity']),r['severity_scale']) for r in group if r['clinical_severity'] is not None and r['severity_scale']}
        if len(severity_values)>1:
            for r in group:r['quality_flags'].append('severity_conflict')
            issue('ALL','severity_conflict',h,'Misma señal con grados o escalas distintas; no se equiparan automáticamente')
        intelligibility_values={(str(r['intelligibility_raw']),r['intelligibility_scale']) for r in group if r['intelligibility_raw'] is not None and r['intelligibility_scale']}
        if len(intelligibility_values)>1:
            for r in group:r['quality_flags'].append('intelligibility_conflict')
            issue('ALL','intelligibility_conflict',h,'Misma señal con anotaciones de inteligibilidad distintas')
        chosen=min(group,key=row_rank)
        # Completa metadatos faltantes solo si todas las copias que los aportan coinciden.
        # No propaga etiquetas clínicas a otros hablantes ni convierte etiologías.
        for field in ('session_id','recording_group_id','prompt_text','transcript'):
            values={r[field] for r in group if r[field]}
            if chosen[field] is None and len(values)==1:chosen[field]=next(iter(values))
        for r in group:
            r.update(canonical_sample_id=chosen['sample_id'],duplicate_group_id=h,is_duplicate=r is not chosen)
        canonical.append(chosen)
    for r in rows:
        ok=r['audio_status']=='ready' and r['split'] in {'train','validation','test'} and bool(r['global_speaker_id']) and not blocked.intersection(r['quality_flags'])
        r['eligible_binary']=bool(ok and r['dysarthria_label'] is not None)
        r['eligible_severity']=bool(ok and r['dysarthria_label']==1 and r['clinical_severity'] is not None and r['severity_scale'] and 'severity_conflict' not in r['quality_flags'])
        r['eligible_intelligibility']=bool(ok and r['intelligibility_raw'] is not None and r['intelligibility_scale'] and 'intelligibility_conflict' not in r['quality_flags'])
    # Un solo micrófono por emisión conocida para los manifiestos de entrenamiento.
    binary_groups=collections.defaultdict(list)
    for r in canonical:
        if r['eligible_binary']:binary_groups[r['recording_group_id'] or 'hash:'+r['pcm_sha256']].append(r)
    binary=[]
    for group in binary_groups.values():
        if len({r['dysarthria_label'] for r in group})>1:
            issue('ALL','recording_label_conflict',group[0]['recording_group_id'],'Emisión con etiquetas opuestas');continue
        binary.append(min(group,key=lambda r:({'head':0,'array':1}.get(r['microphone'],2),r['_priority'],r['sample_id'])))
    # Comprobación interna explícita de las garantías de agrupación.
    for field in ('global_speaker_id','pcm_sha256','file_sha256'):
        checks=collections.defaultdict(set)
        for r in rows:
            if r[field]:checks[r[field]].add(r['split'])
        if any(len(v)>1 for v in checks.values()):raise RuntimeError(f'Fuga de particiones en {field}')
    return sorted(canonical,key=lambda r:r['sample_id']),sorted(binary,key=lambda r:r['sample_id'])


def tabular(source,issue):
    root=Path(source['root']);results=[]
    tables=sorted(root.rglob('*.csv'))+sorted(root.rglob('*.data'))
    for table in tables:
        lines=read_table(table)
        if not lines or not {'name','status'}<=lines[0].keys():continue
        for line in lines:
            row=dict(line)
            row.update(original_corpus='UCI_PARKINSONS',distribution=source['name'],source_path=str(table),
                speaker_code=line['name'].rsplit('_',1)[0],parkinson_label=binary_label(line['status']),
                dysarthria_label=None,eligible_binary=False)
            results.append(row)
    if not results:issue(source['name'],'no_parkinson_table',str(root),'No se encontró tabla name/status')
    return results


def merge(config_path):
    cfg=json.loads(config_path.read_text(encoding='utf-8'))
    base=config_path.resolve().parent
    out=(base/cfg.get('output','merged')).resolve()
    sources=[dict(s) for s in cfg['sources'] if s.get('enabled',True)]
    names=[s['name'] for s in sources]
    if len(names)!=len(set(names)):raise ValueError('Los nombres de fuentes deben ser únicos')
    for s in sources:
        s['root']=str((base/s['root']).resolve())
        root=Path(s['root'])
        if out==root or out.is_relative_to(root) or root.is_relative_to(out):raise ValueError('La salida y las fuentes deben estar en árboles separados')
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):raise ValueError('Instale FFmpeg (incluye ffprobe) y añádalo a PATH')
    if out.exists():raise ValueError(f'La salida ya existe: {out}. Elija otra salida para conservar ejecuciones anteriores.')
    fractions=cfg.get('split_fractions',[0.8,0.1,0.1])
    if len(fractions)!=3 or not all(isinstance(x,(int,float)) and math.isfinite(x) and x>=0 for x in fractions) or abs(sum(fractions)-1)>1e-8 or fractions[0]<=0:
        raise ValueError('split_fractions debe sumar 1 y tener entrenamiento >0')
    out.mkdir(parents=True);(out/'RUNNING').write_text('incomplete\n')
    issues=[]
    def issue(source,kind,path,detail):issues.append(dict(source=source,kind=kind,path=str(path),detail=str(detail)))
    all_rows=[];tables=[];coverage=[]
    adapters={'torgo':torgo,'sdiverse':sdiverse,'neurovoz':neurovoz,'sap':sap,'csv':generic_csv}
    for source in sources:
        root=Path(source['root']);kind=source['adapter']
        if not root.is_dir() or not any(root.iterdir()):
            issue(source['name'],'source_missing',str(root),'Fuente no descargada')
            coverage.append({'source':source['name'],'status':'missing','entries':0})
            if cfg.get('require_all_sources',False):raise ValueError(f'Fuente requerida ausente: {root}')
            continue
        logging.info('Inventariando %s',source['name'])
        if kind=='parkinson_tabular':
            found=tabular(source,issue);tables.extend(found);coverage.append({'source':source['name'],'status':'tabular','entries':len(found)});continue
        if kind not in adapters:raise ValueError(f'Adaptador desconocido: {kind}')
        rows=adapters[kind](source,Index(root),issue)
        if not rows and cfg.get('require_all_sources',False):raise ValueError(f'Fuente requerida sin entradas: {source["name"]}')
        coverage.append({'source':source['name'],'status':'indexed' if rows else 'empty','entries':len(rows)})
        all_rows.extend(rows)
    if not all_rows:raise ValueError('No hay entradas de audio: revise las rutas de config.json')
    ids=[r['sample_id'] for r in all_rows]
    if len(ids)!=len(set(ids)):raise ValueError('Entradas repetidas con el mismo sample_id; revise los metadatos')
    clinical=cfg.get('annotations')
    annotations(all_rows,base/clinical if clinical else None)
    rate=int(cfg.get('sample_rate',16000));workers=int(cfg.get('workers',4));maximum=float(cfg.get('max_audio_seconds',1800))
    if rate<8000 or workers<1 or workers>64 or not math.isfinite(maximum) or maximum<=0:raise ValueError('Parámetros de procesamiento inválidos')
    for r in all_rows:
        if r['clinical_severity'] is not None and not r['severity_scale']:raise ValueError('Gravedad sin escala')
    logging.info('Procesando %d entradas con %d trabajadores',len(all_rows),workers)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        def work(r):return process_audio(r,out,rate,maximum,float(cfg.get('ffmpeg_timeout_seconds',300)))
        processed=[]
        # Lotes acotados: no crea cientos de miles de Future simultáneos para SAP.
        for offset in range(0,len(all_rows),workers*4):
            for r in pool.map(work,all_rows[offset:offset+workers*4]):
                if r.get('_error'):issue(r['distribution'],'audio_error',r['source_path'],r['_error'])
                processed.append(r)
            if len(processed)%100<workers*4:logging.info('%d/%d entradas',len(processed),len(all_rows))
    canonical,binary=finalize(processed,int(cfg.get('seed',42)),fractions,issue)
    severity_groups=collections.defaultdict(list)
    for r in canonical:
        if r['eligible_severity']:severity_groups[r['recording_group_id'] or 'hash:'+r['pcm_sha256']].append(r)
    severity=[min(group,key=row_rank) for group in severity_groups.values()]
    intel=[r for r in canonical if r['eligible_intelligibility']]
    for name,rs in [('manifest_all',processed),('manifest',canonical),('binary',binary),('severity',severity),('intelligibility',intel)]:
        write_csv(out/(name+'.csv'),rs,FIELDS)
        with (out/(name+'.jsonl')).open('w',encoding='utf-8') as f:
            for r in rs:f.write(json_text({k:r.get(k) for k in FIELDS})+'\n')
    if tables:write_csv(out/'parkinson_tabular.csv',tables,sorted({k for r in tables for k in r}))
    write_csv(out/'issues.csv',issues,['source','kind','path','detail'])
    splits={sp:{str(label):len({r['global_speaker_id'] for r in binary if r['split']==sp and r['dysarthria_label']==label}) for label in (0,1)} for sp in ('train','validation','test')}
    for sp,counts in splits.items():
        if not all(counts.values()):logging.warning('%s no tiene ambas clases. No calcular AUC por separado sin comprobarlo.',sp)
    report={'script_version':VERSION,'configuration':cfg,'source_coverage':coverage,
        'input_entries':len(processed),'ready_entries':sum(r['audio_status']=='ready' for r in processed),
        'unique_normalized_audio':len(canonical),'exact_duplicate_entries':sum(bool(r['is_duplicate']) for r in processed),
        'unique_audio_hours':sum(r['duration_s'] for r in canonical)/3600,
        'binary_samples':len(binary),'binary_hours':sum(r['duration_s'] for r in binary)/3600,
        'binary_speakers':len({r['global_speaker_id'] for r in binary}), 'binary_speakers_by_split_and_label':splits,
        'severity_samples':len(severity),'intelligibility_samples':len(intel),'tabular_rows':len(tables),
        'issues_by_kind':dict(collections.Counter(i['kind'] for i in issues)),
        'limitations':['No acoustic near-duplicate detection for cropped/shifted signals.',
            'Official splits preserved; conflicts quarantined. New groups split by speaker/hash components.',
            'Torgo variants with unknown session cannot all be collapsed to one emission.',
            'Other voices and nonzero silence require downstream quality review; no diarization performed.',
            'Source metadata preserved; disease is not converted to dysarthria.',
            'Manifest paths are relative to output; source paths refer to original local files.']}
    (out/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    shutil.copyfile(config_path,out/'config_used.json')
    if not canonical:raise ValueError('No se obtuvo ningún audio utilizable. Consulte issues.csv y summary.json; ejecución incompleta.')
    (out/'RUNNING').unlink();(out/'COMPLETE').write_text(VERSION+'\n')
    logging.info('Terminado: %s | audio único=%d | muestras binarias=%d',out,len(canonical),len(binary))
    return report


def example_config():
    common={'enabled':True,'version':'local-unspecified','channel':0}
    sources=[]
    for name in ('torgo_pranay','torgo_pooja','torgo_hungund'):
        sources.append(dict(common,name=name,adapter='torgo',corpus='TORGO',root='raw/'+name,language='en',
            license='TORGO: academic non-profit; retain original terms',priority={'torgo_pranay':1,'torgo_pooja':2,'torgo_hungund':3}[name]))
    sources.extend([
        dict(common,name='s_diverse',adapter='sdiverse',corpus='S_DIVERSE',root='raw/s_diverse',metadata='data/s-diverse.tsv',language='es',license='Check source annotations and source video rights'),
        dict(common,name='neurovoz',adapter='neurovoz',corpus='NEUROVOZ',root='raw/neurovoz',language='es',license='Dataset terms/Zenodo CC BY-NC-ND 4.0; code license is separate'),
        dict(common,name='sap',adapter='sap',corpus='SAP',root='raw/sap',language='en',license='Institutional SAP data use agreement'),
        dict(common,name='parkinson_tabular',adapter='parkinson_tabular',corpus='UCI_PARKINSONS',root='raw/parkinson_tabular',license='UCI CC BY 4.0 / verify source distribution'),
    ])
    return dict(output='merged',sample_rate=16000,workers=4,seed=42,split_fractions=[0.8,0.1,0.1],
        require_all_sources=False,annotations=None,max_audio_seconds=1800,ffmpeg_timeout_seconds=300,sources=sources)


def init(directory):
    directory.mkdir(parents=True,exist_ok=True)
    target=directory/'config.json'
    if target.exists():raise ValueError(f'Ya existe {target}')
    target.write_text(json.dumps(example_config(),ensure_ascii=False,indent=2),encoding='utf-8')
    for s in example_config()['sources']:(directory/s['root']).mkdir(parents=True,exist_ok=True)
    write_csv(directory/'annotations.template.csv',[],['original_corpus','speaker_id','source_sample_id','dysarthria_label','label_basis','clinical_severity','severity_scale','intelligibility_raw','intelligibility_scale'])
    write_csv(directory/'generic.template.csv',[],['audio_path','speaker_id','sample_id','dysarthria_label','label_basis','label_scope','clinical_severity','severity_scale','language','task_type','original_split'])
    print(f'Configuración creada: {target}')


def download_public(raw):
    """Descarga explícita; nunca se ejecuta como parte de merge ni intenta acceder a SAP/NeuroVoz."""
    raw.mkdir(parents=True,exist_ok=True)
    for name,ref in KAGGLE.items():
        destination=raw/name
        if destination.exists() and any(destination.iterdir()):
            logging.info('Se conserva carpeta no vacía: %s',destination);continue
        destination.mkdir(exist_ok=True)
        # Kaggle gestiona credenciales, autenticación y extracción. No se incluyen claves.
        executable=shutil.which('kaggle')
        if not executable:raise ValueError('Instale la descarga opcional: python -m pip install kaggle')
        result=subprocess.run([executable,'datasets','download','-d',ref,'-p',str(destination),'--unzip'])
        if result.returncode:raise ValueError(f'Falló Kaggle para {ref}. Instale kaggle y configure su autenticación; puede descargarlo manualmente.')
    dest=raw/'s_diverse'/'data';dest.mkdir(parents=True,exist_ok=True)
    target=dest/'s-diverse.tsv'
    if not target.exists():
        url='https://api.github.com/repos/ferugit/s-diverse/contents/data/s-diverse.tsv'
        req=urllib.request.Request(url,headers={'User-Agent':'NeurEYE-dataset-merger','Accept':'application/vnd.github+json'})
        with urllib.request.urlopen(req,timeout=60) as r:data=json.load(r)
        target.write_bytes(base64.b64decode(data['content']))
        (dest/'source_metadata.json').write_text(json.dumps({'url':url,'git_blob_sha':data['sha']},indent=2))
    logging.info('Descargas públicas completadas. SAP y NeuroVoz se importan desde descargas autorizadas.')


def timestamp(value):
    total=0.0
    for token in value.strip().split(':'):total=total*60+float(token)
    return total


def download_sdiverse(tsv,output,cache):
    if not shutil.which('ffmpeg'):raise ValueError('Instale ffmpeg')
    output.mkdir(parents=True,exist_ok=True);cache.mkdir(parents=True,exist_ok=True)
    errors=[];failed=set()
    for line in read_table(tsv):
        source=line['Source'];native=line['Sample_ID'];disease=line.get('Disease') or 'unknown'
        # Metadatos externos no pueden escapar de los directorios de salida.
        if not re.fullmatch(r'[A-Za-z0-9_-]+',native) or not re.fullmatch(r'[A-Za-z0-9_-]+',disease):raise ValueError('Identificador inseguro en TSV')
        dest=output/disease/(native+'.wav');dest.parent.mkdir(exist_ok=True)
        if dest.exists():continue
        if source in failed:errors.append({'sample_id':native,'error':'source_failed'});continue
        source_id=digest(source);cached=cache/(source_id+'.wav')
        try:
            if not cached.exists():
                subprocess.run([sys.executable,'-m','yt_dlp','--no-playlist','-f','bestaudio/best','-x','--audio-format','wav','-o',str(cache/(source_id+'.%(ext)s')),'--',source],check=True,timeout=1200)
            parts=re.split(r'\s+-\s+',line['Timestamp'])
            if len(parts)!=2:raise ValueError('Timestamp debe ser inicio - fin')
            start,end=map(timestamp,parts)
            if start<0 or end<=start:raise ValueError('Intervalo temporal inválido')
            fd,temp=tempfile.mkstemp(suffix='.wav',dir=dest.parent);os.close(fd)
            try:
                subprocess.run(['ffmpeg','-v','error','-nostdin','-y','-i',str(cached),'-ss',str(start),'-t',str(end-start),'-ar','16000','-af','pan=mono|c0=c0','-c:a','pcm_s16le',temp],check=True,timeout=300)
                with wave.open(temp,'rb') as w:
                    if w.getnframes()==0:raise ValueError('Segmento vacío')
                os.replace(temp,dest)
            finally:
                if os.path.exists(temp):os.unlink(temp)
        except (OSError,ValueError,subprocess.SubprocessError) as e:
            if not cached.exists():failed.add(source)
            errors.append({'sample_id':native,'error':str(e)});logging.warning('No se pudo obtener %s: %s',native,e)
    (output/'download_errors.json').write_text(json.dumps(errors,ensure_ascii=False,indent=2))
    if errors:raise ValueError(f'{len(errors)} segmentos fallaron; consulte download_errors.json. Los descargados se conservan.')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',action='version',version=VERSION)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('init',help='Crea configuración y carpetas');p.add_argument('--workspace',type=Path,default=Path('neureye_data'))
    p=sub.add_parser('merge',help='Fusiona datos locales');p.add_argument('--config',type=Path,required=True)
    p=sub.add_parser('download-public',help='Descarga 4 recursos Kaggle y TSV S-DiverSe');p.add_argument('--raw',type=Path,required=True)
    p=sub.add_parser('download-sdiverse',help='Reconstruye segmentos con yt-dlp y FFmpeg');p.add_argument('--tsv',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--cache',type=Path,required=True)
    args=parser.parse_args(argv);logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    try:
        if args.command=='init':init(args.workspace)
        elif args.command=='merge':merge(args.config)
        elif args.command=='download-public':download_public(args.raw)
        else:download_sdiverse(args.tsv,args.output,args.cache)
    except (ValueError,OSError,KeyError,csv.Error,subprocess.SubprocessError) as e:
        logging.error('%s',e);return 2
    return 0


if __name__=='__main__':sys.exit(main())
