"""CPU checks for PTQ command construction."""
import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import reproduce as workflow


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.c=workflow.load_config(ROOT/'configs/reproduce.example.json')

    def test_full_and_smoke_preserve_policy_and_isolate_results(self):
        for model in ('gss','gms','get'):
            c={**self.c,'model':model}
            full,p=workflow.build_command(c,'full')
            smoke,q=workflow.build_command(c,'smoke')
            self.assertNotIn('--max_test',full)
            self.assertEqual(smoke[-2:],['--max_test','2'])
            self.assertEqual(p['work'],q['work']);self.assertNotEqual(p['out'],q['out'])
            self.assertEqual(full[full.index('--n_calib')+1],'64')
            self.assertEqual(full[full.index('--eval_policy')+1],'v2' if model=='gss' else 'v1')
            self.assertEqual(len(c['configs']),9)

    def test_seed_and_variant_have_separate_caches(self):
        paths=set()
        for seed in (0,1,2):
            for variant in ('none','concat_aware'):
                c={**self.c,'seed':seed,'int8_variant':variant}
                _,p=workflow.build_command(c,'full');paths.add(p['work'])
        self.assertEqual(len(paths),6)

    def test_kvasir_split_name(self):
        p=workflow.paths({**self.c,'dataset':'kvasir-instrument'})
        self.assertEqual(p['split'].name,'kvasir_train_test_names.pkl')

    def test_figures_require_explicit_results(self):
        with self.assertRaises(ValueError):workflow.build_command(self.c,'figures')

    def test_training_seed_is_not_calibration_seed(self):
        cmd,_=workflow.build_command({**self.c,'seed':2},'resume')
        self.assertIn('--resume',cmd);self.assertEqual(cmd[cmd.index('--seed')+1],'0')
        with self.assertRaises(ValueError):workflow.build_command({**self.c,'model':'gms'},'train')

    def test_invalid_config_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'bad.json'
            for override in ({'run_tag':'../oops'},{'seed':-1},{'configs':[]},{'n_calib':0},{'stream':'typo'}):
                p.write_text(json.dumps({**self.c,**override}))
                with self.assertRaises(ValueError):workflow.load_config(p)

    def test_existing_results_refused_before_gpu_import(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);_,paths=workflow.build_command(self.c,'full',root)
            paths['out'].mkdir(parents=True);(paths['out']/'partial.txt').write_text('keep')
            argv=['reproduce.py','--config',str(ROOT/'configs/reproduce.example.json'),'--action','full']
            with patch.object(workflow,'ROOT',root),patch.object(sys,'argv',argv),patch.object(workflow,'preflight') as check:
                with self.assertRaisesRegex(RuntimeError,'Refusing to overwrite'):workflow.main()
                check.assert_not_called()
            self.assertEqual((paths['out']/'partial.txt').read_text(),'keep')

    def test_generated_flags_exist_in_production_cli(self):
        production=ROOT/'scripts/run_experiments.py'
        tree=ast.parse(production.read_text())
        flags={a.value for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='add_argument'
               for a in n.args if isinstance(a,ast.Constant) and isinstance(a.value,str) and a.value.startswith('--')}
        for model in ('get','gms','gss'):
            cmd,_=workflow.build_command({**self.c,'model':model},'smoke')
            self.assertTrue({a for a in cmd if a.startswith('--')} <= flags)

    def test_cli_dry_run_no_cuda_import_required(self):
        r=subprocess.run([sys.executable,str(ROOT/'scripts/reproduce.py'),'--config',str(ROOT/'configs/reproduce.example.json'),
                          '--action','full','--seed','2','--dry-run'],capture_output=True,text=True)
        self.assertEqual(r.returncode,0,r.stderr);self.assertIn('--seed 2',r.stdout);self.assertNotIn('--max_test',r.stdout)
