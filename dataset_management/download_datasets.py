#!/usr/bin/env python3
"""Descarga los corpus de NeurEYE en ./datasets. Python >=3.10.

PREPARACIÓN (con el venv activado):
    python -m pip install huggingface_hub pyarrow yt-dlp kaggle
    brew install ffmpeg deno                      # macOS/Homebrew, para S-DiverSe

EJECUCIÓN:
    python download_datasets.py
    python download_datasets.py --output datasets
    python download_datasets.py --only parkinson_tabular
    python download_datasets.py --only torgo_huggingface

FUENTES: tres copias TORGO de Kaggle, TORGO de Hugging Face, Parkinson tabular,
S-DiverSe, SAP y NeuroVoz. Las cuatro distribuciones TORGO son la misma cohorte.
No se fusionan ni se añaden participantes nuevos por descargar más copias.

SAP Y NEUROVOZ requieren acceso autorizado. Sin acceso se crean sus carpetas
con instrucciones y se marcan pendientes. Una vez que tenga sus archivos:
    python download_datasets.py --only sap --sap-local /ruta/release.zip
    python download_datasets.py --only neurovoz --neurovoz-local /ruta/carpeta

También acepta enlaces DIRECTOS de descarga ya autorizados:
    python download_datasets.py --access-config accesos.json
Formato de accesos.json (no publique enlaces privados):
    {"sap":[{"url":"https://enlace-autorizado/release.zip",
              "filename":"release.zip","sha256":"checksum-opcional"}],
     "neurovoz":[{"url":"https://enlace-autorizado/neurovoz.zip",
                   "filename":"neurovoz.zip"}]}
No inicia sesión automáticamente ni evita restricciones de acceso.

La descarga pública de Kaggle intenta la API sin credenciales; si falla,
intenta la CLI oficial usando su autenticación local. No incluye claves.
S-DiverSe necesita vídeos disponibles y yt-dlp/FFmpeg; puede necesitar Deno.
    python download_datasets.py --skip-sdiverse-audio  # solo TSV; informa parcial

SALIDA:
    datasets/torgo_huggingface/{repository,audio,metadata.csv}
    datasets/{torgo_pranay,torgo_pooja,torgo_hungund,parkinson_tabular}/
    datasets/s_diverse/data/{s-diverse.tsv,audio}/
    datasets/{sap,neurovoz}/
    datasets/_archives/              archivos descargados
    datasets/_cache/sdiverse/        vídeos de origen reutilizables
    datasets/download_report.json   estado por fuente, sin enlaces privados

Puede repetir el comando: reutiliza transferencias/archivos completos y
reintenta las fuentes fallidas. No considere completo un directorio por existir:
revise download_report.json. Exit 1=fallos, 2=pendientes con --require-all.
Los WAV de HF conservan su contenido; no necesitan TorchCodec, PyTorch ni GPU.
Las etiquetas de gravedad son de hablante y mantienen la escala de la fuente.
Este script descarga y exporta; no entrena ni valida un diagnóstico clínico.

PRUEBAS LOCALES:
    python download_datasets.py --self-test
"""
from __future__ import annotations
import argparse
import base64
import csv
import hashlib
import http.client
import json
import logging
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
import zipfile

VERSION='1.0.0'
KAGGLE={
 'torgo_pranay':'pranaykoppula/torgo-audio',
 'torgo_pooja':'poojag718/dysarthria-and-nondysarthria-speech-dataset',
 'torgo_hungund':'iamhungundji/dysarthria-detection',
 'parkinson_tabular':'debasisdotcom/parkinson-disease-detection',
}
ALL=['torgo_huggingface',*KAGGLE,'s_diverse','sap','neurovoz']
HF_REPO='abnerh/TORGO-database'
S_COMMIT='2c18dc8a145dd2ff39d142c5ec57a30186ced748'
ACCESS={
 'sap':('https://speechaccessibilityproject.beckman.illinois.edu/conduct-research-through-the-project',
        'Solicite acceso institucional y firme el acuerdo. Después importe la descarga autorizada con --sap-local o --access-config.'),
 'neurovoz':('https://zenodo.org/records/13647600',
             'Solicite acceso a los archivos restringidos. Después importe la descarga autorizada con --neurovoz-local o --access-config.'),
}


def clean_error(exc):
    return re.sub(r'https?://[^\s\]\)\'\"]+','[URL omitida]',str(exc))[-1600:]


def atomic_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.json_',dir=path.parent);os.close(fd)
    try:
        Path(name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def fetch_json(url):
    req=urllib.request.Request(url,headers={'User-Agent':'NeurEYE-datasets/'+VERSION})
    with urllib.request.urlopen(req,timeout=60) as r:return json.load(r)


def download(url,target,expected_sha=None,retries=3):
    """Transferencia reanudable. Un 200 ante Range reemplaza el parcial, no lo concatena."""
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    if target.is_file() and (not expected_sha or sha256(target)==expected_sha):return target
    part=target.with_name(target.name+'.part');meta=part.with_name(part.name+'.json')
    for attempt in range(retries):
        try:
            offset=part.stat().st_size if part.exists() else 0
            headers={'User-Agent':'NeurEYE-datasets/'+VERSION,'Accept-Encoding':'identity'}
            if offset:
                headers['Range']=f'bytes={offset}-'
                if meta.exists():
                    old=json.loads(meta.read_text());validator=old.get('etag') or old.get('last_modified')
                    if validator:headers['If-Range']=validator
            req=urllib.request.Request(url,headers=headers)
            with urllib.request.urlopen(req,timeout=90) as r:
                status=r.getcode();append=status==206 and offset>0
                if status==206:
                    value=r.headers.get('Content-Range','')
                    match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+|\*)',value)
                    if not match or int(match[1])!=offset:raise ValueError('Respuesta Range incoherente; no se concatena')
                if not append:offset=0
                atomic_json(meta,{'etag':r.headers.get('ETag'),'last_modified':r.headers.get('Last-Modified')})
                length=r.headers.get('Content-Length');expected=int(length) if length else None
                received=0;last=time.monotonic()
                with part.open('ab' if append else 'wb') as f:
                    while True:
                        block=r.read(1024*1024)
                        if not block:break
                        f.write(block);received+=len(block)
                        if time.monotonic()-last>=5:
                            logging.info('%s: %.1f MB',target.name,(offset+received)/1e6);last=time.monotonic()
                if expected is not None and received!=expected:raise OSError('Transferencia incompleta; se conserva .part')
            if expected_sha and sha256(part)!=expected_sha:
                part.unlink(missing_ok=True);meta.unlink(missing_ok=True)
                raise ValueError('SHA-256 incorrecto; se reiniciará la descarga')
            os.replace(part,target);meta.unlink(missing_ok=True);return target
        except urllib.error.HTTPError as e:
            if e.code==416:
                # No se supone completo un parcial cuyo tamaño no haya sido validado.
                part.unlink(missing_ok=True);meta.unlink(missing_ok=True)
            elif e.code in (401,403,404):raise RuntimeError(f'HTTP {e.code}: acceso no autorizado o recurso no disponible') from None
            if attempt+1==retries:raise RuntimeError(f'Descarga fallida, HTTP {e.code}') from None
        except (OSError,ValueError,http.client.HTTPException,urllib.error.URLError) as e:
            if attempt+1==retries:raise RuntimeError(clean_error(e)) from None
        time.sleep(min(2**attempt,4))
    raise RuntimeError('Descarga no finalizada')


def safe_destination(root,name):
    name=name.replace('\\','/')
    pure=PurePosixPath(name)
    if pure.is_absolute() or '..' in pure.parts or re.match(r'^[A-Za-z]:',name) or '\x00' in name:
        raise ValueError('Ruta insegura dentro del archivo comprimido')
    dest=root.joinpath(*pure.parts)
    if not dest.resolve().is_relative_to(root.resolve()):raise ValueError('Una ruta o enlace sale del destino')
    return dest


def copy_atomic(stream,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.extract_',dir=dest.parent);os.close(fd)
    try:
        with open(name,'wb') as f:shutil.copyfileobj(stream,f,1024*1024)
        os.replace(name,dest)
    finally:
        if os.path.exists(name):os.unlink(name)


def extract(archive,dest):
    """ZIP/tar sin enlaces ni escapes de directorio. CRC ZIP se verifica al leer."""
    dest.mkdir(parents=True,exist_ok=True);inventory=[]
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            members=z.infolist()
            # Valida todos los nombres antes de escribir.
            for item in members:
                safe_destination(dest,item.filename)
                if stat.S_ISLNK(item.external_attr>>16):raise ValueError('ZIP con enlace simbólico no admitido')
            for item in members:
                target=safe_destination(dest,item.filename)
                if item.is_dir():target.mkdir(parents=True,exist_ok=True);continue
                with z.open(item) as f:copy_atomic(f,target)
                inventory.append({'path':target.relative_to(dest).as_posix(),'size':target.stat().st_size})
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            members=t.getmembers()
            for item in members:
                safe_destination(dest,item.name)
                if not item.isfile() and not item.isdir():raise ValueError('TAR con enlaces o entradas especiales no admitido')
            for item in members:
                target=safe_destination(dest,item.name)
                if item.isdir():target.mkdir(parents=True,exist_ok=True);continue
                with t.extractfile(item) as f:copy_atomic(f,target)
                inventory.append({'path':target.relative_to(dest).as_posix(),'size':target.stat().st_size})
    else:raise ValueError('La descarga no es un ZIP/TAR válido; podría ser una página de acceso')
    if not inventory:raise ValueError('Archivo comprimido sin archivos')
    return inventory


def receipt_ok(dest,key):
    path=dest/'.download_complete.json'
    if not path.is_file():return None
    try:
        data=json.loads(path.read_text())
        if data.get('key')!=key:return None
        if not data.get('inventory'):return None
        for item in data['inventory']:
            p=safe_destination(dest,item['path'])
            if not p.is_file() or p.stat().st_size!=item['size']:return None
        return data
    except (OSError,ValueError,KeyError):return None


def complete(dest,key,inventory,**details):
    record={'key':key,'inventory':inventory,**details}
    atomic_json(dest/'.download_complete.json',record)
    return record


def kaggle_source(name,root):
    ref=KAGGLE[name];dest=root/name;archive=root/'_archives'/name/(ref.split('/')[1]+'.zip')
    if receipt_ok(dest,ref):return {'status':'downloaded','reused':True,'folder':str(dest)}
    def cli_download(reason):
        cli=shutil.which('kaggle')
        if not cli:raise RuntimeError(f'{reason}. Instale kaggle y configure su autenticación, o descargue manualmente.')
        archive.parent.mkdir(parents=True,exist_ok=True)
        result=subprocess.run([cli,'datasets','download','-d',ref,'-p',str(archive.parent)],capture_output=True,text=True)
        if result.returncode:raise RuntimeError('La CLI Kaggle no pudo descargarlo. Revise su autenticación y el acceso al dataset.')
    version=None
    try:version=fetch_json('https://www.kaggle.com/api/v1/datasets/view/'+ref).get('currentVersionNumber')
    except Exception:pass
    if not archive.exists():
        try:download('https://www.kaggle.com/api/v1/datasets/download/'+ref,archive)
        except RuntimeError as e:
            cli_download(str(e))
    if not zipfile.is_zipfile(archive):
        os.replace(archive,archive.with_name(archive.name+'.invalid'))
        cli_download('La API pública no entregó un ZIP válido')
    try:inventory=extract(archive,dest)
    except (ValueError,zipfile.BadZipFile,tarfile.TarError) as e:
        # Evita reintentar indefinidamente una respuesta HTML guardada como .zip.
        archive.rename(archive.with_name(archive.name+'.invalid'))
        raise RuntimeError(f'Archivo inválido, conservado con sufijo .invalid: {clean_error(e)}') from None
    complete(dest,ref,inventory,source_version=version,archive_sha256=sha256(archive))
    return {'status':'downloaded','folder':str(dest),'files':len(inventory),'source_version':version}


HF_FIELDS=['audio_path','speaker_id','sample_id','original_corpus','language','task_type','session_id','microphone',
 'recording_group_id','transcript','dysarthria_label','label_basis','label_scope','clinical_severity','severity_scale',
 'speech_status_original','severity_original','gender_original','duration_original','source_revision']


def export_hf(parquets,dest,revision):
    try:import pyarrow.parquet as pq
    except ImportError:raise RuntimeError('Falta pyarrow: python -m pip install pyarrow') from None
    inventory=[];count=0;ids=set();expected=sum(pq.ParquetFile(p).metadata.num_rows for p in parquets)
    csv_path=dest/'metadata.csv';fd,temp=tempfile.mkstemp(prefix='.metadata_',dir=dest);os.close(fd)
    try:
        with open(temp,'w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=HF_FIELDS);writer.writeheader()
            for parquet in parquets:
                for batch in pq.ParquetFile(parquet).iter_batches(batch_size=16):
                    for row in batch.to_pylist():
                        audio=row['audio'];filename=Path(str(audio.get('path') or '').replace('\\','/')).name
                        match=re.fullmatch(r'([FM]C?\d{2})_(\d+)_(arrayMic|headMic)_(\d+)\.wav',filename,re.I)
                        if not match:raise ValueError('Nombre TORGO HF no reconocido: '+filename)
                        if filename in ids:raise ValueError('Nombre de audio HF repetido: '+filename)
                        ids.add(filename);data=audio.get('bytes')
                        if not isinstance(data,bytes) or not data:raise ValueError('Parquet sin audio embebido: '+filename)
                        speaker,session,mic,utt=match.groups();speaker=speaker.upper()
                        target=dest/'audio'/filename
                        if not target.exists() or target.stat().st_size!=len(data) or sha256(target)!=hashlib.sha256(data).hexdigest():
                            import io
                            copy_atomic(io.BytesIO(data),target)
                        status=str(row.get('speech_status','')).lower()
                        label={'healthy':0,'dysarthria':1}.get(status)
                        if label is None:raise ValueError('speech_status inesperado en HF')
                        if label!=(0 if 'C' in speaker else 1):raise ValueError('Etiqueta HF contradictoria con hablante')
                        severity=row.get('severity')
                        clinical=severity if label==1 and severity in {'mild','moderate','moderate-severe','severe'} else None
                        writer.writerow(dict(audio_path='audio/'+filename,speaker_id=speaker,sample_id=Path(filename).stem,
                            original_corpus='TORGO',language='en',task_type='word_or_restricted_sentence',session_id=session,
                            microphone=mic,recording_group_id=f'TORGO:{speaker}:S{int(session)}:U{int(utt)}',
                            transcript=row.get('transcription'),dysarthria_label=label,label_basis='TORGO cohort, HF distribution',
                            label_scope='speaker',clinical_severity=clinical,
                            severity_scale='TORGO speaker categories reported in HF card (Frenchay-based literature)' if clinical else None,
                            speech_status_original=row.get('speech_status'),severity_original=severity,
                            gender_original=row.get('gender'),duration_original=row.get('duration'),source_revision=revision))
                        inventory.append({'path':target.relative_to(dest).as_posix(),'size':len(data)});count+=1
                        if count%1000==0:logging.info('TORGO HF: %d/%d WAV exportados',count,expected)
        if count!=expected or not count:raise ValueError('Recuento HF incompleto o vacío')
        os.replace(temp,csv_path)
    finally:
        if os.path.exists(temp):os.unlink(temp)
    inventory.append({'path':'metadata.csv','size':csv_path.stat().st_size})
    return inventory,count


def huggingface_source(root,revision=None,workers=4):
    dest=root/'torgo_huggingface';dest.mkdir(parents=True,exist_ok=True)
    # Se conserva la revisión ya descargada salvo petición explícita de otra.
    old=receipt_ok(dest,HF_REPO)
    if old and (not revision or revision==old.get('revision')):
        return {'status':'downloaded','reused':True,'folder':str(dest),'revision':old['revision'],'rows':old['rows']}
    # Comprueba la dependencia de exportación antes de descargar los shards grandes.
    try:import pyarrow.parquet
    except ImportError:raise RuntimeError('Falta pyarrow: python -m pip install pyarrow') from None
    try:from huggingface_hub import HfApi,snapshot_download
    except ImportError:raise RuntimeError('Falta huggingface_hub: python -m pip install huggingface_hub') from None
    info=HfApi().dataset_info(HF_REPO,revision=revision);revision=info.sha
    repository=dest/'repository'
    snapshot_download(repo_id=HF_REPO,repo_type='dataset',revision=revision,local_dir=repository,
        allow_patterns=['README.md','data/*.parquet'],max_workers=workers)
    # Solo shards de la revisión elegida; ignora restos de otras revisiones.
    names=sorted(s.rfilename for s in info.siblings if s.rfilename.startswith('data/') and s.rfilename.endswith('.parquet'))
    if not names:raise ValueError('La revisión HF no contiene shards Parquet')
    parquets=[repository/n for n in names]
    inventory,count=export_hf(parquets,dest,revision)
    for name in ['README.md',*names]:
        p=repository/name
        if p.is_file():inventory.append({'path':p.relative_to(dest).as_posix(),'size':p.stat().st_size})
    complete(dest,HF_REPO,inventory,revision=revision,rows=count)
    return {'status':'downloaded','folder':str(dest),'revision':revision,'rows':count}


def seconds(value):
    total=0.0
    for x in value.strip().split(':'):total=total*60+float(x)
    return total


def valid_segment(path,duration):
    try:
        with wave.open(str(path),'rb') as w:
            return w.getnchannels()==1 and w.getsampwidth()==2 and w.getframerate()==16000 and abs(w.getnframes()/16000-duration)<.15
    except (OSError,EOFError,wave.Error):return False


def sdiverse_source(root,metadata_only=False):
    dest=root/'s_diverse';data=dest/'data';data.mkdir(parents=True,exist_ok=True);tsv=data/'s-diverse.tsv'
    key='s-diverse:'+S_COMMIT
    if not metadata_only and receipt_ok(dest,key):return {'status':'downloaded','reused':True,'folder':str(dest)}
    if not tsv.is_file():
        url=f'https://api.github.com/repos/ferugit/s-diverse/contents/data/s-diverse.tsv?ref={S_COMMIT}'
        response=fetch_json(url);raw=base64.b64decode(response['content'])
        import io
        copy_atomic(io.BytesIO(raw),tsv)
    with tsv.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f,delimiter='\t'))
    if not rows or not {'Source','Timestamp','Sample_ID','Disease'}<=rows[0].keys():raise ValueError('TSV S-DiverSe no reconocido')
    if metadata_only:return {'status':'partial','folder':str(dest),'detail':'TSV descargado; audio omitido expresamente','segments_expected':len(rows)}
    if not shutil.which('ffmpeg'):raise RuntimeError('Falta ffmpeg. En macOS/Homebrew: brew install ffmpeg deno')
    try:import yt_dlp
    except ImportError:raise RuntimeError('Falta yt-dlp: python -m pip install -U yt-dlp') from None
    cache=root/'_cache'/'sdiverse';cache.mkdir(parents=True,exist_ok=True)
    inventory=[{'path':'data/s-diverse.tsv','size':tsv.stat().st_size}];errors=[];failed_sources=set()
    for number,row in enumerate(rows,1):
        native=row['Sample_ID'];disease=row['Disease'];url=row['Source']
        if not re.fullmatch(r'[A-Za-z0-9_-]+',native) or not re.fullmatch(r'[A-Za-z0-9_-]+',disease):raise ValueError('Identificador S-DiverSe inválido')
        try:
            interval=re.split(r'\s+-\s+',row['Timestamp'])
            if len(interval)!=2:raise ValueError('Timestamp no reconocido')
            start,end=map(seconds,interval);duration=end-start
            if start<0 or duration<=0:raise ValueError('Intervalo no válido')
            output=data/'audio'/disease/(native+'.wav');output.parent.mkdir(parents=True,exist_ok=True)
            if not valid_segment(output,duration):
                if url in failed_sources:raise RuntimeError('Vídeo de origen no disponible en esta ejecución')
                video=cache/(hashlib.sha256(url.encode()).hexdigest()+'.wav')
                if not video.is_file():
                    options={'format':'bestaudio/best','noplaylist':True,'outtmpl':str(video.with_suffix(''))+'.%(ext)s',
                        'postprocessors':[{'key':'FFmpegExtractAudio','preferredcodec':'wav'}],
                        'retries':3,'socket_timeout':60,'remote_components':['ejs:github']}
                    try:
                        with yt_dlp.YoutubeDL(options) as ydl:ydl.download([url])
                        if not video.is_file():raise RuntimeError('No se obtuvo WAV del vídeo')
                    except Exception:
                        failed_sources.add(url);raise
                fd,temp=tempfile.mkstemp(suffix='.wav',dir=output.parent);os.close(fd)
                try:
                    subprocess.run(['ffmpeg','-v','error','-nostdin','-y','-i',str(video),'-ss',str(start),'-t',str(duration),
                        '-af','pan=mono|c0=c0','-ar','16000','-c:a','pcm_s16le',temp],check=True,capture_output=True,timeout=300)
                    if not valid_segment(Path(temp),duration):raise ValueError('El segmento está vacío o su duración no coincide')
                    os.replace(temp,output)
                finally:
                    if os.path.exists(temp):os.unlink(temp)
            inventory.append({'path':output.relative_to(dest).as_posix(),'size':output.stat().st_size})
            if number%20==0:logging.info('S-DiverSe: %d/%d segmentos revisados',number,len(rows))
        except Exception as e:
            errors.append({'sample_id':native,'error':clean_error(e)})
            logging.warning('S-DiverSe %s: %s',native,clean_error(e))
    atomic_json(dest/'download_errors.json',errors)
    if errors:return {'status':'partial','folder':str(dest),'segments_available':len(inventory)-1,'segments_expected':len(rows),
        'errors':len(errors),'detail':'Reejecute para reintentar los segmentos que faltan; consulte download_errors.json'}
    complete(dest,key,inventory,revision=S_COMMIT,segments=len(rows))
    return {'status':'downloaded','folder':str(dest),'segments':len(rows)}


def restricted_source(name,root,local=None,entries=None):
    dest=root/name;dest.mkdir(parents=True,exist_ok=True);url,note=ACCESS[name]
    (dest/'ACCESS_REQUIRED.md').write_text(f'# {name}\n\n{note}\n\n{url}\n',encoding='utf-8')
    if local:
        local=Path(local).expanduser().resolve()
        key='local:'+str(local)
        if receipt_ok(dest,key):return {'status':'imported_local','reused':True,'folder':str(dest)}
        if local.is_dir():
            if dest.resolve().is_relative_to(local):raise ValueError('El origen local no puede contener al destino')
            inventory=[]
            paths=sorted(local.rglob('*'))
            if any(p.is_symlink() for p in paths):raise ValueError('El directorio local contiene enlaces; use una copia sin enlaces')
            for path in paths:
                if path.is_file():
                    target=safe_destination(dest,path.relative_to(local).as_posix())
                    with path.open('rb') as f:copy_atomic(f,target)
                    inventory.append({'path':target.relative_to(dest).as_posix(),'size':target.stat().st_size})
            if not inventory:raise ValueError('Directorio local vacío')
        elif local.is_file():inventory=extract(local,dest)
        else:raise ValueError('No existe el archivo o directorio autorizado indicado')
        complete(dest,key,inventory)
        return {'status':'imported_local','folder':str(dest),'files':len(inventory),'detail':'Importación local; no certifica que el proveedor haya entregado toda su colección'}
    if entries:
        # El identificador no revela URLs ni credenciales en los recibos.
        key='authorized:'+hashlib.sha256(json.dumps(entries,sort_keys=True).encode()).hexdigest()
        if receipt_ok(dest,key):return {'status':'downloaded_authorized','reused':True,'folder':str(dest)}
        inventory=[];filenames=set()
        for entry in entries:
            filename=entry['filename']
            if Path(filename).name!=filename or '\\' in filename or not filename:raise ValueError('filename debe ser un nombre simple')
            if filename in filenames:raise ValueError('Dos descargas autorizadas tienen el mismo filename')
            filenames.add(filename)
            if urllib.parse.urlparse(entry['url']).scheme!='https':raise ValueError('Los enlaces autorizados deben usar HTTPS')
            archive=root/'_archives'/name/(key.split(':')[1][:12]+'_'+filename)
            download(entry['url'],archive,entry.get('sha256'))
            inventory.extend(extract(archive,dest))
        complete(dest,key,inventory)
        return {'status':'downloaded_authorized','folder':str(dest),'files':len(inventory)}
    return {'status':'pending_access','folder':str(dest),'instructions':note,'request_access_url':url}


def run(args):
    root=args.output.expanduser().resolve();root.mkdir(parents=True,exist_ok=True)
    access=json.loads(args.access_config.read_text()) if args.access_config else {}
    if not isinstance(access,dict):raise ValueError('access-config debe contener un objeto JSON')
    selected=args.only or ALL
    report_path=root/'download_report.json'
    previous={}
    if report_path.is_file():
        try:previous=json.loads(report_path.read_text()).get('sources',{})
        except (ValueError,OSError):pass
    report={'script_version':VERSION,'output':str(root),'selected_this_run':selected,'sources':previous}
    for name in selected:
        logging.info('=== %s ===',name)
        try:
            if name=='torgo_huggingface':result=huggingface_source(root,args.hf_revision,args.workers)
            elif name in KAGGLE:result=kaggle_source(name,root)
            elif name=='s_diverse':result=sdiverse_source(root,args.skip_sdiverse_audio)
            else:result=restricted_source(name,root,getattr(args,name+'_local'),access.get(name))
        except KeyboardInterrupt:
            report['sources'][name]={'status':'interrupted','detail':'Puede repetir el comando para reintentar'}
            atomic_json(report_path,report);raise
        except Exception as e:
            result={'status':'failed','error':clean_error(e)};logging.error('%s: %s',name,clean_error(e))
        report['sources'][name]=result;atomic_json(report_path,report)
    print('\nEstado de esta ejecución:')
    for name in selected:print(f'  {name:23s} {report["sources"][name]["status"]}')
    print(f'\nInforme: {report_path}')
    statuses=[report['sources'][n]['status'] for n in selected]
    if any(s in {'failed','partial','interrupted'} for s in statuses):return 1
    if 'pending_access' in statuses:
        print('SAP/NeuroVoz pendientes no se consideran descargados. Consulte las instrucciones de sus carpetas.')
        if args.require_all:return 2
    return 0


def self_test():
    import io
    import unittest
    from unittest.mock import patch
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    import threading
    class Tests(unittest.TestCase):
        def setUp(self):self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        def tearDown(self):self.temp.cleanup()
        def archive(self,filename='valid.zip',name='folder/a.txt',data=b'hello'):
            path=self.root/filename
            with zipfile.ZipFile(path,'w') as z:z.writestr(name,data)
            return path
        def test_zip_extract_and_receipt(self):
            dest=self.root/'out';items=extract(self.archive(),dest);complete(dest,'key',items)
            self.assertTrue(receipt_ok(dest,'key'));self.assertFalse(receipt_ok(dest,'other'))
            (dest/'folder'/'a.txt').unlink();self.assertIsNone(receipt_ok(dest,'key'))
        def test_zip_traversal_rejected_before_writing(self):
            self.assertRaises(ValueError,extract,self.archive(name='../escape.txt'),self.root/'out')
            self.assertFalse((self.root/'escape.txt').exists())
        def test_windows_traversal_rejected(self):
            for name in ('C:/escape','..\\escape','/absolute'):
                self.assertRaises(ValueError,safe_destination,self.root,name)
        def test_zip_symlink_rejected(self):
            path=self.root/'link.zip';entry=zipfile.ZipInfo('link');entry.create_system=3;entry.external_attr=(stat.S_IFLNK|0o777)<<16
            with zipfile.ZipFile(path,'w') as z:z.writestr(entry,'/outside')
            self.assertRaises(ValueError,extract,path,self.root/'out')
        def test_tar_extract_and_link_rejection(self):
            path=self.root/'ok.tar.gz'
            with tarfile.open(path,'w:gz') as t:
                item=tarfile.TarInfo('a.txt');item.size=3;t.addfile(item,io.BytesIO(b'abc'))
            self.assertEqual(extract(path,self.root/'out')[0]['size'],3)
            path=self.root/'bad.tar'
            with tarfile.open(path,'w') as t:
                item=tarfile.TarInfo('link');item.type=tarfile.SYMTYPE;item.linkname='/outside';t.addfile(item)
            self.assertRaises(ValueError,extract,path,self.root/'out2')
        def test_html_is_not_an_archive(self):
            p=self.root/'fake.zip';p.write_text('<html>login</html>');self.assertRaises(ValueError,extract,p,self.root/'out')
        def test_restricted_remains_pending(self):
            result=restricted_source('sap',self.root)
            self.assertEqual(result['status'],'pending_access');self.assertFalse((self.root/'sap'/'.download_complete.json').exists())
        def test_local_authorized_import(self):
            result=restricted_source('neurovoz',self.root,local=self.archive());self.assertEqual(result['status'],'imported_local')
            self.assertTrue(restricted_source('neurovoz',self.root,local=self.archive())['reused'])
        def test_local_import_cannot_contain_destination(self):
            self.assertRaises(ValueError,restricted_source,'sap',self.root,local=self.root)
        def test_redacts_private_url(self):
            self.assertNotIn('secret',clean_error(RuntimeError('Error https://host/file?token=secret happened')))
        def test_kaggle_html_response_falls_back_to_cli(self):
            from types import SimpleNamespace
            archive=self.root/'_archives'/'parkinson_tabular'/'parkinson-disease-detection.zip'
            def fake_download(url,target,*args):
                target.parent.mkdir(parents=True,exist_ok=True);target.write_text('<html>login</html>');return target
            def fake_cli(*args,**kwargs):
                with zipfile.ZipFile(archive,'w') as z:z.writestr('table.csv','name,status\na_1,1\n')
                return SimpleNamespace(returncode=0)
            with patch(__name__+'.fetch_json',return_value={'currentVersionNumber':2}),patch(__name__+'.download',side_effect=fake_download),patch('shutil.which',return_value='/fake/kaggle'),patch('subprocess.run',side_effect=fake_cli):
                result=kaggle_source('parkinson_tabular',self.root)
            self.assertEqual(result['status'],'downloaded');self.assertTrue(archive.with_name(archive.name+'.invalid').exists())

        def test_hf_export_embedded_bytes(self):
            try:import pyarrow as pa;import pyarrow.parquet as pq
            except ImportError:self.skipTest('Instale pyarrow para probar exportación Parquet');return
            audio=io.BytesIO()
            with wave.open(audio,'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(b'\x01\x00'*1600)
            rows=[{'audio':{'path':'FC01_1_arrayMic_0066.wav','bytes':audio.getvalue()},'speech_status':'healthy','severity':'typical','transcription':'alpha','gender':'female','duration':.1},
                {'audio':{'path':'M02_1_headMic_0066.wav','bytes':audio.getvalue()},'speech_status':'dysarthria','severity':'severe','transcription':'hello','gender':'male','duration':.1}]
            parquet=self.root/'a.parquet';pq.write_table(pa.Table.from_pylist(rows),parquet);dest=self.root/'export';dest.mkdir()
            items,n=export_hf([parquet],dest,'revision');self.assertEqual(n,2);self.assertEqual(len(items),3)
            with (dest/'metadata.csv').open() as f:out=list(csv.DictReader(f))
            self.assertEqual(out[0]['dysarthria_label'],'0');self.assertEqual(out[0]['clinical_severity'],'')
            self.assertEqual(out[1]['clinical_severity'],'severe');self.assertEqual(out[1]['speaker_id'],'M02')
            self.assertEqual((dest/'audio'/'M02_1_headMic_0066.wav').read_bytes(),audio.getvalue())
        def test_download_resume_and_range_ignored(self):
            content=b'0123456789'*100
            class Handler(BaseHTTPRequestHandler):
                def log_message(self,*a):pass
                def do_GET(self):
                    start=int(self.headers.get('Range','bytes=0-').split('=')[1].split('-')[0])
                    if self.path=='/ignored':start=0
                    self.send_response(206 if start else 200)
                    if start:self.send_header('Content-Range',f'bytes {start}-{len(content)-1}/{len(content)}')
                    self.send_header('Content-Length',str(len(content)-start));self.end_headers();self.wfile.write(content[start:])
            server=ThreadingHTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                for endpoint in ('range','ignored'):
                    target=self.root/(endpoint+'.bin');target.with_name(target.name+'.part').write_bytes(content[:200])
                    download(f'http://127.0.0.1:{server.server_port}/{endpoint}',target)
                    self.assertEqual(target.read_bytes(),content)
            finally:server.shutdown();server.server_close();thread.join()
        def test_invalid_download_checksum_does_not_finalize(self):
            target=self.root/'target.bin'
            self.assertRaises(RuntimeError,download,self.archive().as_uri(),target,'0'*64,1)
            self.assertFalse(target.exists())
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    return 0 if result.wasSuccessful() else 1


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output',type=Path,default=Path('datasets'),help='Carpeta destino, relativa al directorio actual')
    parser.add_argument('--only',nargs='+',choices=ALL,help='Solo estas fuentes; por defecto, todas')
    parser.add_argument('--workers',type=int,default=4,help='Descargas concurrentes de shards HF')
    parser.add_argument('--hf-revision',help='Commit HF; por defecto reutiliza revisión previa o fija la actual al iniciar')
    parser.add_argument('--skip-sdiverse-audio',action='store_true')
    parser.add_argument('--sap-local',type=Path,help='ZIP/TAR o carpeta autorizada de SAP')
    parser.add_argument('--neurovoz-local',type=Path,help='ZIP/TAR o carpeta autorizada de NeuroVoz')
    parser.add_argument('--access-config',type=Path,help='JSON con enlaces directos autorizados')
    parser.add_argument('--require-all',action='store_true',help='Código 2 si queda acceso restringido pendiente')
    parser.add_argument('--self-test',action='store_true',help='Pruebas locales sin descargar corpus completos')
    args=parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    if args.self_test:return self_test()
    if args.workers<1:parser.error('--workers debe ser positivo')
    try:return run(args)
    except KeyboardInterrupt:print('\nInterrumpido. Puede volver a ejecutar el comando.');return 130
    except Exception as e:logging.error('%s',clean_error(e));return 1


if __name__=='__main__':sys.exit(main())
