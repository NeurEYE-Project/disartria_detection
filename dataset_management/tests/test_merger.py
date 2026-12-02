"""Pruebas de integración con señales sintéticas; no contienen datos de pacientes."""
import contextlib
import csv
import io
import json
import math
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
import wave
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import merge_datasets as m


def wav(path,freq=220,rate=16000,seconds=.2,channels=1):
    path.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(path),'wb') as w:
        w.setnchannels(channels);w.setsampwidth(2);w.setframerate(rate)
        frames=bytearray()
        for i in range(round(rate*seconds)):
            for c in range(channels):frames.extend(struct.pack('<h',int(12000*math.sin(2*math.pi*(freq+c*70)*i/rate))))
        w.writeframes(bytes(frames))


class MergerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()
    def source(self,name,corpus='TORGO',adapter='torgo'):
        root=self.root/name;root.mkdir(exist_ok=True)
        return dict(name=name,corpus=corpus,adapter=adapter,root=str(root),language='en')
    def process(self,r,output=None):
        return m.process_audio(r,output or self.root/'out',16000,2,30)

    def test_torgo_names_and_session_missing(self):
        cases=[('F_Dys/wav_headMic_F01/wav_headMic_F01_0001.wav',('F01',None,'1','head')),
            ('F_Con/wav_arrayMic_FC01S02/wav_arrayMic_FC01S02_0042.wav',('FC01','2','42','array')),
            ('torgo_data/non_dysarthria_female/FC03_Session2_0146.wav',('FC03','2','146',None)),
            ('Dysarthria and Non Dysarthria/Dataset/Female_dysarthria/F01/Session1/Wav/0001.wav',('F01','1','1',None)),
            ('M_Dys/wav_arrayMic_M03S02/wav_arrayMic_M03S02_0094.wavTMP.wav',('M03','2','94','array'))]
        for path,want in cases:self.assertEqual(m.torgo_identity(Path(path)),want)
        self.assertIsNone(m.torgo_identity(Path('F99/Session1/0001.wav')))
        self.assertIsNone(m.torgo_identity(Path('FC03S02/.wav')))

    def test_binary_strings_are_not_python_truthiness(self):
        for v in ('No','0','non_dysarthria','False'):self.assertEqual(m.binary_label(v),0)
        for v in ('Yes','1','dysarthria','True'):self.assertEqual(m.binary_label(v),1)
        for v in ('PD','HC','Parkinson',''):self.assertRaises(ValueError,m.binary_label,v)

    def test_path_resolution_rejects_ambiguous_basename(self):
        src=self.source('paths');root=Path(src['root'])
        wav(root/'F01'/'0001.wav');wav(root/'FC01'/'0001.wav',330)
        index=m.Index(root)
        self.assertIsNone(index.resolve('0001.wav'))
        self.assertEqual(index.resolve('/kaggle/input/old/F01/0001.wav'),root/'F01'/'0001.wav')
        self.assertIsNone(index.resolve('/outside/0001.wav'))

    def test_sdiverse_missing_audio_still_visible(self):
        src=self.source('sdiv','S_DIVERSE','sdiverse');root=Path(src['root']);src['metadata']='segments.tsv'
        m.write_csv(root/'segments.tsv',[{'Sample_ID':'A','Speaker_ID':'P1','Disease':'PARKINSON','Intelligibility':'High'}],['Sample_ID','Speaker_ID','Disease','Intelligibility'])
        rows=m.sdiverse(src,m.Index(root),lambda *a:None)
        self.assertIsNone(rows[0]['dysarthria_label']);self.assertEqual(rows[0]['intelligibility_value'],5)
        self.assertEqual(rows[0]['audio_status'],'missing');self.assertFalse(rows[0]['eligible_binary'])

    def test_neurovoz_pd_and_hc_are_not_dysarthria_labels(self):
        src=self.source('neuro','NEUROVOZ','neurovoz');root=Path(src['root'])
        wav(root/'PD_A1_0003.wav');wav(root/'HC_ESPONTANEA_0004.wav',330)
        rows=m.neurovoz(src,m.Index(root),lambda *a:None)
        self.assertTrue(all(r['dysarthria_label'] is None for r in rows))
        self.assertEqual({r['speaker_id'] for r in rows},{'3','4'})
        self.assertEqual({r['task_type'] for r in rows},{'vowel','spontaneous'})

    def test_sap_native_json_preserves_ratings_and_official_split(self):
        src=self.source('sap','SAP','sap');root=Path(src['root']);wav(root/'Dev'/'speaker'/'speaker_1_2.wav')
        data={'Contributor ID':'SPEAKER','Etiology':'Parkinson','Files':[{'Filename':'speaker_1_2.wav','Prompt':{'Transcript':'hola','Prompt Text':'hola','Category Description':'Spontaneous Speech Prompts'},'Ratings':{'Intelligibility':4}}]}
        (root/'Dev'/'speaker.json').write_text(json.dumps(data))
        rows=m.sap(src,m.Index(root),lambda *a:None)
        self.assertEqual(len(rows),1);r=rows[0]
        self.assertEqual(r['speaker_id'],'speaker');self.assertEqual(r['original_split'],'validation')
        self.assertIsNone(r['dysarthria_label']);self.assertEqual(r['metadata_original']['file_metadata']['Ratings']['Intelligibility'],4)

    def test_decode_resample_select_channel_and_content_hash(self):
        src=self.source('decode');path=Path(src['root'])/'a.wav';wav(path,rate=8000,channels=2)
        r=self.process(m.base_row(src,path,'a','F01'))
        self.assertEqual(r['audio_status'],'ready');self.assertEqual(r['sample_rate_original'],8000)
        with wave.open(str(self.root/'out'/r['audio_path']),'rb') as w:
            self.assertEqual(w.getframerate(),16000);self.assertEqual(w.getnchannels(),1)
        self.assertAlmostEqual(r['duration_s'],.2,places=3)
        r2=m.base_row(src,path,'b','F01');r2['_channel']=1;r2=self.process(r2)
        self.assertNotEqual(r['pcm_sha256'],r2['pcm_sha256'])

    def test_invalid_channel_and_corrupt_file_do_not_succeed(self):
        src=self.source('bad');path=Path(src['root'])/'bad.wav';path.write_bytes(b'broken')
        self.assertEqual(self.process(m.base_row(src,path,'a','F01'))['audio_status'],'error')
        wav(path);r=m.base_row(src,path,'b','F01');r['_channel']=8
        self.assertEqual(self.process(r)['audio_status'],'error')

    def test_overlong_audio_is_not_silently_truncated(self):
        src=self.source('long');path=Path(src['root'])/'a.wav';wav(path,seconds=.4)
        r=m.process_audio(m.base_row(src,path,'a','F01'),self.root/'out',16000,.1,30)
        self.assertEqual(r['audio_status'],'error');self.assertIsNone(r['audio_path'])

    def test_duplicates_with_opposite_labels_cannot_enter_binary(self):
        src=self.source('conflict');path=Path(src['root'])/'a.wav';wav(path)
        rows=[]
        for label in (0,1):
            r=m.base_row(src,path,str(label),str(label));r.update(dysarthria_label=label,label_scope='speaker');rows.append(self.process(r))
        unique,binary=m.finalize(rows,42,[.8,.1,.1],lambda *a:None)
        self.assertEqual(len(unique),1);self.assertEqual(binary,[])
        self.assertTrue(all('duplicate_label_conflict' in r['quality_flags'] for r in rows))
        self.assertEqual(len({r['split'] for r in rows}),1)

    def test_conflicting_severity_is_not_arbitrarily_selected(self):
        src=self.source('grades');path=Path(src['root'])/'a.wav';wav(path)
        rows=[]
        for degree in ('mild','severe'):
            r=m.base_row(src,path,degree,'F01');r.update(dysarthria_label=1,label_scope='speaker',clinical_severity=degree,severity_scale='same scale');rows.append(self.process(r))
        _,binary=m.finalize(rows,42,[1,0,0],lambda *a:None)
        self.assertEqual(len(binary),1);self.assertTrue(all(not r['eligible_severity'] for r in rows))
        self.assertTrue(all('severity_conflict' in r['quality_flags'] for r in rows))

    def test_official_split_conflict_quarantines_speaker(self):
        src=self.source('split');rows=[]
        for i,split in enumerate(('train','test')):
            path=Path(src['root'])/f'{i}.wav';wav(path,220+i*100)
            r=m.base_row(src,path,str(i),'same');r.update(dysarthria_label=1,original_split=split);rows.append(self.process(r))
        _,binary=m.finalize(rows,42,[.8,.1,.1],lambda *a:None)
        self.assertEqual(binary,[]);self.assertEqual({r['split'] for r in rows},{'quarantine'})

    def test_speaker_partitions_and_order_are_stable(self):
        src=self.source('stable');rows=[]
        for i in range(8):
            for j in range(2):
                r=m.base_row(src,None,f'{i}_{j}',str(i));r.update(dysarthria_label=i%2,label_scope='speaker');rows.append(r)
        m.finalize(rows,42,[.8,.1,.1],lambda *a:None)
        original={r['sample_id']:r['split'] for r in rows}
        m.finalize(list(reversed(rows)),42,[.8,.1,.1],lambda *a:None)
        self.assertEqual(original,{r['sample_id']:r['split'] for r in rows})
        for speaker in {r['speaker_id'] for r in rows}:self.assertEqual(len({r['split'] for r in rows if r['speaker_id']==speaker}),1)

    def test_annotations_require_basis_and_do_not_infer_severity(self):
        src=self.source('clinical','NEUROVOZ');r=m.base_row(src,None,'PD_A1_0003','3')
        path=self.root/'annotations.csv'
        fields=['original_corpus','speaker_id','source_sample_id','dysarthria_label','label_basis','clinical_severity','severity_scale']
        m.write_csv(path,[dict(original_corpus='NEUROVOZ',speaker_id='3',dysarthria_label='1',label_basis='Professional assessment')],fields)
        m.annotations([r],path);self.assertEqual(r['dysarthria_label'],1);self.assertIsNone(r['clinical_severity'])
        m.write_csv(path,[dict(original_corpus='NEUROVOZ',speaker_id='3',dysarthria_label='1',label_basis='')],fields)
        self.assertRaises(ValueError,m.annotations,[r],path)

    def test_all_zero_audio_cannot_link_unrelated_speakers(self):
        src=self.source('zero');path=Path(src['root'])/'zero.wav'
        path.parent.mkdir(parents=True,exist_ok=True)
        with wave.open(str(path),'wb') as w:
            w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(bytes(6400))
        r=self.process(m.base_row(src,path,'zero','F01'))
        self.assertEqual(r['audio_status'],'error');self.assertIsNone(r['pcm_sha256'])
        self.assertIn('all_zero_audio',r['quality_flags'])

    def test_recording_annotation_overrides_speaker_regardless_of_order(self):
        src=self.source('scopes','NEUROVOZ');r=m.base_row(src,None,'sample','3')
        path=self.root/'annotations.csv';fields=['original_corpus','speaker_id','source_sample_id','dysarthria_label','label_basis']
        entries=[dict(original_corpus='NEUROVOZ',speaker_id='3',source_sample_id='sample',dysarthria_label='1',label_basis='recording review'),
            dict(original_corpus='NEUROVOZ',speaker_id='3',source_sample_id='',dysarthria_label='0',label_basis='speaker review')]
        m.write_csv(path,entries,fields);m.annotations([r],path)
        self.assertEqual(r['dysarthria_label'],1);self.assertEqual(r['label_basis'],'recording review')
        m.write_csv(path,list(reversed(entries)),fields);m.annotations([r],path)
        self.assertEqual(r['dysarthria_label'],1);self.assertEqual(r['label_scope'],'recording')

    def test_full_merge_all_seven_sources(self):
        cfg=m.example_config();cfg.update(output='merged',workers=2,split_fractions=[1,0,0]);
        by={s['name']:s for s in cfg['sources']}
        for s in cfg['sources']:(self.root/s['root']).mkdir(parents=True,exist_ok=True)
        def root(name):return self.root/by[name]['root']
        head=root('torgo_pranay')/'F_Dys'/'wav_headMic_F01'/'wav_headMic_F01_0001.wav';wav(head)
        wav(root('torgo_pranay')/'F_Dys'/'wav_arrayMic_F01S01'/'wav_arrayMic_F01S01_0001.wav',330)
        wav(root('torgo_pranay')/'F_Con'/'wav_headMic_FC01S01'/'wav_headMic_FC01S01_0001.wav',440)
        pooja=root('torgo_pooja')/'F01'/'Session1'/'Wav'/'0001.wav';pooja.parent.mkdir(parents=True);shutil.copyfile(head,pooja)
        m.write_csv(root('torgo_pooja')/'data_with_path.csv',[
            {'Wav_path':'/kaggle/input/old/F01/Session1/Wav/0001.wav','Is_dysarthria':'Yes','Prompts':'hello'},
            {'Wav_path':'/kaggle/input/old/F03/Session1/Wav/9999.wav','Is_dysarthria':'Yes'}],['Wav_path','Is_dysarthria','Prompts'])
        hung=root('torgo_hungund')/'torgo_data'/'dysarthria_female'/'F01_Session1_0001.wav';hung.parent.mkdir(parents=True);shutil.copyfile(head,hung)
        sroot=root('s_diverse');(sroot/'data').mkdir();wav(sroot/'data'/'audio'/'ALS'/'ALS_M01_01.wav',550)
        m.write_csv(sroot/'data'/'s-diverse.tsv',[{'Sample_ID':'ALS_M01_01','Speaker_ID':'ALS_M01','Disease':'ALS','Intelligibility':'Low'}],['Sample_ID','Speaker_ID','Disease','Intelligibility'])
        wav(root('neurovoz')/'PD_A1_0003.wav',660)
        saproot=root('sap');wav(saproot/'Dev'/'person_1_2.wav',770)
        (saproot/'Dev'/'person.json').write_text(json.dumps({'Contributor ID':'person','Etiology':'Parkinson','Files':[{'Filename':'person_1_2.wav','Prompt':{'Transcript':'hello'}}]}))
        m.write_csv(root('parkinson_tabular')/'Parkinsson disease.csv',[{'name':'person_1','status':'1','HNR':'2.0'}],['name','status','HNR'])
        config=self.root/'config.json';config.write_text(json.dumps(cfg))
        summary=m.merge(config);out=self.root/'merged';rows=m.read_table(out/'manifest_all.csv');binary=m.read_table(out/'binary.csv')
        self.assertTrue((out/'COMPLETE').exists());self.assertFalse((out/'RUNNING').exists())
        self.assertEqual(summary['exact_duplicate_entries'],2);self.assertEqual(summary['binary_samples'],2)
        self.assertEqual(summary['tabular_rows'],1);self.assertEqual(len(summary['source_coverage']),7)
        self.assertEqual(summary['issues_by_kind']['missing_csv_audio'],1)
        self.assertEqual({r['original_corpus'] for r in binary},{'TORGO'})
        self.assertTrue(all(not r['dysarthria_label'] for r in rows if r['original_corpus'] in {'SAP','NEUROVOZ','S_DIVERSE'}))
        self.assertEqual(len({r['split'] for r in rows if r['original_corpus']=='TORGO' and r['speaker_id']=='F01'}),1)
        canonical=m.read_table(out/'manifest.csv')
        head_row=next(r for r in canonical if r['distribution']=='torgo_pranay' and r['microphone']=='head' and r['speaker_id']=='F01')
        self.assertEqual(head_row['session_id'],'1');self.assertEqual(head_row['prompt_text'],'hello')
        self.assertRaises(ValueError,m.merge,config) # No sobrescribe una ejecución.

    def test_init_and_optional_missing_sources(self):
        workspace=self.root/'workspace'
        with contextlib.redirect_stdout(io.StringIO()):m.init(workspace)
        path=workspace/'config.json';cfg=json.loads(path.read_text());cfg['sources']=[cfg['sources'][0],cfg['sources'][3]]
        wav(workspace/cfg['sources'][0]['root']/'M01'/'Session1'/'wav_headMic'/'0001.wav')
        path.write_text(json.dumps(cfg));summary=m.merge(path)
        self.assertEqual(summary['source_coverage'][1]['status'],'missing')

    def test_unknown_speaker_stays_out_of_training(self):
        src=self.source('anon');path=Path(src['root'])/'anon.wav';wav(path)
        r=m.base_row(src,path,'anon');r.update(dysarthria_label=1);r=self.process(r)
        _,binary=m.finalize([r],42,[.8,.1,.1],lambda *a:None)
        self.assertEqual(binary,[]);self.assertEqual(r['split'],'unassigned')


if __name__=='__main__':unittest.main(verbosity=2)
