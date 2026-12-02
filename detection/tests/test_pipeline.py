import contextlib
import csv
import io
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from types import SimpleNamespace as Args
import wave

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import dysarthria as d


def wav(path,frequency=200,seconds=.4,channels=1):
    path.parent.mkdir(parents=True,exist_ok=True)
    values=bytearray()
    for i in range(round(16000*seconds)):
        for c in range(channels):values.extend(struct.pack('<h',int(10000*math.sin(2*math.pi*(frequency+c*70)*i/16000))))
    with wave.open(str(path),'wb') as f:
        f.setnchannels(channels);f.setsampwidth(2);f.setframerate(16000);f.writeframes(values)


def fake_features(root):
    rng=np.random.default_rng(42);rows=[];X=[]
    for y in (0,1):
        for speaker in range(6):
            for recording in range(2):
                identity=f'C{y}:{speaker}'
                rows.append(dict(id=f'{identity}_{recording}',speaker=identity,y=y,corpus='SYNTHETIC',
                    language='en',split='test' if speaker==5 else '',split_group='',
                    recording_group='',seconds=10,window_hash=f'{identity}_{recording}'))
                X.append(rng.normal(0,.2,8)+(y*2-1))
    d.assign_groups(rows)
    config=dict(model_id='synthetic-tests-only',revision='not-a-real-encoder',layer=12,pooling='meanstd',window_seconds=10,min_seconds=2,channel=0)
    path=root/'features.npz'
    with path.open('wb') as f:np.savez_compressed(f,X=np.array(X,dtype=np.float32),rows_json=json.dumps(rows),encoder_json=json.dumps(config))
    return path,np.array(X,dtype=np.float32),rows


class PipelineTests(unittest.TestCase):
    def setUp(self):self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()

    def test_center_crop_is_exactly_ten_seconds(self):
        x=np.arange(16*16000,dtype=np.float32)+1;y,start=d.crop_audio(x)
        self.assertEqual(len(y),10*16000);self.assertEqual(start,3);np.testing.assert_array_equal(y,x[3*16000:13*16000])

    def test_short_recording_is_not_repeated_or_padded(self):
        x=np.ones(3*16000,dtype=np.float32);y,start=d.crop_audio(x)
        self.assertEqual(len(y),len(x));self.assertEqual(start,0)
        self.assertRaises(ValueError,d.crop_audio,np.ones(1600,dtype=np.float32))

    def test_silent_window_is_rejected(self):
        x=np.zeros(20*16000,dtype=np.float32);x[:16000]=1
        self.assertRaises(ValueError,d.crop_audio,x)

    def test_real_ffmpeg_decoding_channel_and_invalid_audio(self):
        path=self.root/'stereo.wav';wav(path,channels=2)
        a,q=d.decode_audio(path,0);b,_=d.decode_audio(path,1)
        self.assertEqual(len(a),6400);self.assertEqual(q['original_channels'],2)
        self.assertFalse(np.allclose(a,b));self.assertRaises(ValueError,d.decode_audio,path,3)
        path.write_bytes(b'broken');self.assertRaises(Exception,d.decode_audio,path)

    def test_prepare_keeps_only_explicit_labels(self):
        path=self.root/'audio.wav';wav(path)
        table=self.root/'manifest.csv';fields=['audio_path','speaker_id','original_corpus','sample_id','dysarthria_label','etiology','language']
        with table.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
            w.writerow(dict(audio_path='audio.wav',speaker_id='F01',original_corpus='TORGO',sample_id='one',dysarthria_label=1,language='en'))
            w.writerow(dict(audio_path='audio.wav',speaker_id='PD1',original_corpus='NEUROVOZ',sample_id='two',etiology='Parkinson',language='es'))
        d.prepare(Args(manifest=table,audio_root=None,output=self.root/'prepared',max_per_speaker=0,seed=42))
        rows=[json.loads(l) for l in (self.root/'prepared/manifest.jsonl').read_text().splitlines()]
        self.assertEqual(len(rows),1);self.assertEqual(rows[0]['speaker'],'TORGO:F01')

    def test_conflicting_labels_same_speaker_are_rejected(self):
        self.assertRaises(ValueError,d.validate_speaker_labels,[{'speaker':'x','y':0},{'speaker':'x','y':1}])

    def test_duplicate_graph_preserves_connections_after_deduplication(self):
        rows=[dict(speaker='a',y=1,window_hash='same'),dict(speaker='b',y=1,window_hash='same'),dict(speaker='b',y=1,window_hash='other')]
        d.assign_groups(rows);kept=[rows[0],rows[2]];d.assign_groups(kept)
        self.assertEqual(kept[0]['group'],kept[1]['group'])

    def test_exact_duplicate_with_conflicting_labels_rejected(self):
        self.assertRaises(ValueError,d.assign_groups,[dict(speaker='a',y=0,window_hash='same'),dict(speaker='b',y=1,window_hash='same')])

    def test_duplicate_or_speaker_cannot_cross_development_and_test(self):
        rows=[dict(speaker='a',y=1,split='train'),dict(speaker='a',y=1,split='test')]
        self.assertRaises(ValueError,d.assign_groups,rows)

    def test_grouped_folds_have_both_classes_and_disjoint_speakers(self):
        _,_,rows=fake_features(self.root)
        for a,b in d.folds(rows,5,42):
            self.assertFalse({rows[i]['speaker'] for i in a}&{rows[i]['speaker'] for i in b})
            self.assertEqual({rows[i]['y'] for i in b},{0,1})

    def test_patient_weights_do_not_reward_repeated_recordings(self):
        rows=[dict(speaker='one',y=0)]*9+[dict(speaker='two',y=0),dict(speaker='three',y=1)]
        w=d.patient_weights(rows);self.assertAlmostEqual(w[:9].sum(),w[9]);self.assertAlmostEqual(w[9],w[10])
        w=d.patient_weights(rows,True);self.assertAlmostEqual(w[:10].sum(),w[10])

    def test_scaler_is_fitted_only_on_training_rows(self):
        X=np.array([[0,0],[1,1],[3,3],[4,4]],dtype=np.float32)
        rows=[dict(speaker=str(i),y=int(i>1)) for i in range(4)]
        fit=d.fit_classifier(X,rows,1);np.testing.assert_allclose(fit['scaler'].mean_,[2,2])
        probabilities=d.score(fit,np.array([[1000,1000]],dtype=np.float32));self.assertTrue(np.isfinite(probabilities).all())
        np.testing.assert_allclose(fit['scaler'].mean_,[2,2])

    def test_threshold_uses_requested_validation_sensitivity(self):
        y=np.array([0,0,1,1]);p=np.array([.1,.7,.6,.9]);w=np.ones(4)
        threshold=d.choose_threshold(y,p,w,1)
        self.assertEqual(threshold,.6)
        self.assertEqual(d.metrics(y,p,p>=threshold,w)['sensitivity'],1)

    def test_cluster_bootstrap_returns_finite_intervals(self):
        _,_,rows=fake_features(self.root);p=np.array([.8 if r['y'] else .2 for r in rows]);result=d.bootstrap_ci(rows,p,p>=.5,30,42)
        self.assertEqual(result['balanced_accuracy']['low'],1)

    def test_nested_training_and_holdout_are_separate(self):
        path,X,rows=fake_features(self.root)
        args=Args(features=path,output=self.root/'model',holdout_corpus=None,folds=3,inner_folds=2,C=[.1,1],seed=42,target_sensitivity=.9,bootstrap=10)
        report=d.train(args);model=d.joblib.load(args.output/'model.joblib')
        self.assertEqual(report['test_samples_used_in_training_or_selection'],0)
        self.assertTrue((args.output/'nested_predictions.csv').exists());self.assertIn('heldout_test',report)
        self.assertEqual(report['nested_cv']['speakers'],10);self.assertEqual(report['heldout_test']['speakers'],2)
        dev=np.array([i for i,r in enumerate(rows) if r['split']!='test']);weights=d.patient_weights([rows[i] for i in dev],True)
        np.testing.assert_allclose(model['scaler'].mean_,np.average(X[dev],axis=0,weights=weights))
        self.assertFalse(any(s.endswith(':5') for s in model['training_speakers']))
        self.assertFalse(model['clinical_validation'])

    def test_holdout_corpus_must_exist(self):
        path,_,_=fake_features(self.root)
        args=Args(features=path,output=self.root/'out',holdout_corpus=['ABSENT'])
        self.assertRaisesRegex(ValueError,'ausente',d.train,args)

    def test_too_few_independent_patients_fails(self):
        rows=[dict(speaker='a',group='a',y=0),dict(speaker='b',group='b',y=1)]
        self.assertRaises(ValueError,lambda:list(d.folds(rows,5,42)))

    def test_real_tiny_transformer_and_prediction_interface(self):
        import torch
        from transformers import Wav2Vec2Config,Wav2Vec2Model,Wav2Vec2FeatureExtractor
        torch.set_num_threads(1)
        directory=self.root/'tiny';directory.mkdir()
        config=Wav2Vec2Config(hidden_size=16,num_hidden_layers=2,num_attention_heads=2,intermediate_size=32,
            conv_dim=(8,8,8),conv_stride=(5,4,4),conv_kernel=(10,3,3),num_conv_pos_embeddings=16,num_conv_pos_embedding_groups=2,
            mask_time_prob=0,hidden_dropout=0,attention_dropout=0,feat_proj_dropout=0)
        Wav2Vec2Model(config).save_pretrained(directory)
        Wav2Vec2FeatureExtractor(return_attention_mask=True).save_pretrained(directory)
        ec=dict(model_id=str(directory),revision=None,layer=1,pooling='meanstd',window_seconds=1,min_seconds=.2,channel=0)
        encoder=d.Encoder(ec,'cpu');path=self.root/'patient.wav';wav(path)
        audio,_=d.decode_audio(path);vector=encoder.embed(audio)
        self.assertEqual(vector.shape,(32,));self.assertTrue(np.isfinite(vector).all())
        other=encoder.embed(audio);np.testing.assert_allclose(vector,other,atol=1e-6)
        rng=np.random.default_rng(4);X=rng.normal(size=(6,32)).astype(np.float32)
        rows=[dict(speaker=str(i),y=i%2) for i in range(6)]
        classifier=d.fit_classifier(X,rows,1)
        artifact=dict(**classifier,encoder=encoder.config,threshold=.5,training_languages=['en'])
        model_path=self.root/'test_model.joblib';d.joblib.dump(artifact,model_path)
        with contextlib.redirect_stdout(io.StringIO()):result=d.predict(Args(model=model_path,audio=path,language='es',device='cpu',output=None))
        self.assertFalse(result['score_is_clinical_probability']);self.assertFalse(result['clinical_validation'])
        self.assertTrue(any('idioma' in w for w in result['warnings']))
        self.assertEqual(result['seconds_analyzed'],.4)
        # Verifica también el flujo real de extracción y la reutilización de caché.
        path2=self.root/'second.wav';wav(path2,frequency=450)
        manifest=self.root/'manifest.jsonl'
        entries=[dict(id='one',path=str(path),speaker='a',y=0,corpus='TEST',language='en',split='',split_group=''),
            dict(id='two',path=str(path2),speaker='b',y=1,corpus='TEST',language='en',split='',split_group='')]
        manifest.write_text(''.join(json.dumps(r)+'\n' for r in entries))
        args=Args(manifest=manifest,output=self.root/'real_features.npz',cache=self.root/'cache',model_id=str(directory),revision=None,layer=1,pooling='meanstd',window_seconds=1,min_seconds=.2,channel=0,device='cpu')
        d.extract(args);X,loaded,_=d.load_features(args.output);self.assertEqual(X.shape,(2,32))
        args.output=self.root/'reused_features.npz';d.extract(args);again,_,_=d.load_features(args.output)
        np.testing.assert_array_equal(X,again)


if __name__=='__main__':unittest.main(verbosity=2)
