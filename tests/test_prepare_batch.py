"""abench prepare: where sources are downloaded, how they are checked, and how a case stops for the operator."""
import hashlib
import http.server
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'tools' / 'prepare'))
import batch  # noqa: E402

REV = 'a' * 40


class DownloadPlanTest(unittest.TestCase):
    def test_sources_map_to_files_below_the_case_raw_directory(self):
        plan = batch.downloads
        self.assertEqual(plan({'name': 'Qwen2.5-0.5B/', 'url': f'https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/{REV}',
                               'files': ['config.json', 'model.safetensors']}),
                         [(f'https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/{REV}/config.json', 'Qwen2.5-0.5B/config.json'),
                          (f'https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/{REV}/model.safetensors', 'Qwen2.5-0.5B/model.safetensors')])
        self.assertEqual(plan({'name': 'gpt2 tokenizer', 'note': 'RAW/gpt2/', 'files': ['vocab.json'],
                               'url': f'https://huggingface.co/datasets/o/r/tree/{REV}'}),
                         [(f'https://huggingface.co/datasets/o/r/resolve/{REV}/vocab.json', 'gpt2/vocab.json')])
        self.assertEqual(plan({'name': 'ETTh1', 'note': 'RAW/ETT-small/ETTh1.csv',
                               'url': f'https://github.com/o/r/blob/{REV}/ETT-small/ETTh1.csv'}),
                         [(f'https://raw.githubusercontent.com/o/r/{REV}/ETT-small/ETTh1.csv', 'ETT-small/ETTh1.csv')])
        self.assertEqual(plan({'name': 'a.hdf5', 'path': '1D/Burgers/Train', 'url': 'https://x.org/a.hdf5'}),
                         [('https://x.org/a.hdf5', '1D/Burgers/Train/a.hdf5')])
        self.assertEqual(plan({'name': 'ProteinGym DMS (v1.3)', 'url': 'https://x.org/files/DMS.zip?download=1'}),
                         [('https://x.org/files/DMS.zip?download=1', 'DMS.zip')])
        self.assertEqual(plan({'name': '../escape', 'url': 'https://x.org/f.bin'}), [('https://x.org/f.bin', 'f.bin')])
        for nothing in ({'name': 'gym-pusht', 'url': 'https://github.com/huggingface/gym-pusht'},
                        {'name': 'MQAR', 'generator': 'cases/A-LIN-002/harness/mqar.py'},
                        {'name': 'repo/', 'url': f'https://huggingface.co/o/r/tree/{REV}'}):
            self.assertEqual(plan(nothing), [])

    def test_every_case_has_a_download_plan_with_unique_destinations(self):
        import csv
        with (ROOT / 'verify.csv').open(newline='') as f:
            cases = [r['case_id'] for r in csv.DictReader(f)]
        for case in cases:
            paths = [p for s in batch.sources(case) for _, p in batch.downloads(s)]
            self.assertEqual(len(paths), len(set(paths)), case)
            self.assertFalse([p for p in paths if p.startswith('/') or '..' in Path(p).parts], case)


class ServedFiles:
    """A local HTTP server: path -> (content type, body)."""
    def __init__(self, files):
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                kind, body = files[self.path]
                self.send_response(200)
                self.send_header('Content-Type', kind)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass
        self.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self.server.server_port}'

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


class DownloadTest(unittest.TestCase):
    def test_files_are_fetched_checked_and_web_pages_left_to_the_operator(self):
        body = b'col\n1\n'
        # A private download cache: a checksummed source is cached by URL, and a cache shared with earlier runs held
        # entries for 127.0.0.1 URLs, so a reused port turned the first fetch into a cache hit (fetched 0).
        with ServedFiles({'/a.csv': ('text/csv', body), '/page': ('text/html; charset=utf-8', b'<html>login</html>')}) as web, \
                tempfile.TemporaryDirectory() as raw, tempfile.TemporaryDirectory() as cache, \
                patch.dict('os.environ', {'NO_PROXY': '127.0.0.1', 'no_proxy': '127.0.0.1', 'ABENCH_DOWNLOAD_CACHE': cache}):
            good = {'name': 'a.csv', 'url': web.url + '/a.csv', 'sha256': hashlib.sha256(body).hexdigest(),
                    'md5': hashlib.md5(body).hexdigest(), 'size': str(len(body))}
            page = {'name': 'data.hdf5', 'url': web.url + '/page'}
            with patch.object(batch, 'sources', return_value=[good, page]):
                got = batch.download('X-1', Path(raw))
                self.assertEqual((got['files'], got['fetched']), (1, 1))
                self.assertIn('serves a web page', got['manual'][0])
                self.assertEqual((Path(raw) / 'a.csv').read_bytes(), body)
                self.assertEqual(batch.download('X-1', Path(raw))['fetched'], 0)          # already there
            with patch.object(batch, 'sources', return_value=[dict(good, sha256='0' * 64)]):
                with self.assertRaisesRegex(ValueError, 'sha256 mismatch'):
                    batch.download('X-1', Path(raw))
                self.assertFalse((Path(raw) / 'a.csv').exists())                          # fetched again next time


class ShortServer:
    """A local HTTP server for one file that announces its full Content-Length but closes the connection after `cut`
    bytes on the first request; later requests honour Range (206) and may declare a Google Cloud Storage md5."""
    def __init__(self, body, cut, md5=None, offset=None):
        self.ranges = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                first = not outer.ranges
                start = int((self.headers.get('Range') or 'bytes=0-')[6:].rstrip('-') or 0)
                outer.ranges.append(self.headers.get('Range'))
                if offset is not None and self.headers.get('Range'):      # answers another range than asked
                    start = offset
                self.send_response(206 if self.headers.get('Range') else 200)
                self.send_header('Content-Type', 'application/zip')
                self.send_header('Content-Length', str(len(body) - start))
                if start:
                    self.send_header('Content-Range', f'bytes {start}-{len(body) - 1}/{len(body)}')
                if md5:
                    self.send_header('x-goog-hash', 'crc32c=AAAAAA==')
                    self.send_header('x-goog-hash', 'md5=' + md5)
                self.end_headers()
                self.wfile.write(body[start:cut] if first else body[start:])
                self.close_connection = True

            def log_message(self, *args):
                pass
        self.served = ServedFiles({})
        self.served.server.RequestHandlerClass = Handler
        self.url = self.served.url + '/360_v2.zip'

    def __enter__(self):
        self.served.__enter__()
        return self

    def __exit__(self, *exc):
        self.served.__exit__(*exc)


class TruncatedDownloadTest(unittest.TestCase):
    """A download that ends before the server's Content-Length is a failed download, resumed next time."""

    def setUp(self):
        raw, cache = tempfile.TemporaryDirectory(), tempfile.TemporaryDirectory()
        self.addCleanup(raw.cleanup)
        self.addCleanup(cache.cleanup)
        self.raw, self.cache = Path(raw.name), cache.name
        environment = patch.dict('os.environ', {'NO_PROXY': '127.0.0.1', 'no_proxy': '127.0.0.1',
                                                'ABENCH_DOWNLOAD_CACHE': self.cache})
        environment.start()
        self.addCleanup(environment.stop)
        self.body = bytes(range(256)) * 400

    def download(self, url):
        with patch.object(batch, 'sources', return_value=[{'name': '360_v2.zip', 'url': url}]):
            return batch.download('V-3DG-005', self.raw)

    def test_a_short_file_fails_keeps_no_final_name_and_is_resumed(self):
        with ShortServer(self.body, cut=30000) as web:
            with self.assertRaisesRegex(batch.IncompleteDownload, 'received 30000 of 102400 bytes'):
                self.download(web.url)
            self.assertFalse((self.raw / '360_v2.zip').exists())
            self.assertEqual((self.raw / '360_v2.zip.part').stat().st_size, 30000)
            self.assertEqual(self.download(web.url), {'files': 1, 'fetched': 1, 'manual': []})
            self.assertEqual(web.ranges, [None, 'bytes=30000-'])
        self.assertEqual((self.raw / '360_v2.zip').read_bytes(), self.body)
        self.assertFalse((self.raw / '360_v2.zip.part').exists())

    def test_a_range_other_than_the_one_asked_for_is_not_appended(self):
        with ShortServer(self.body, cut=30000, offset=10) as web:
            with self.assertRaisesRegex(batch.IncompleteDownload, 'received 30000'):
                self.download(web.url)
            with self.assertRaisesRegex(batch.IncompleteDownload, 'another byte range'):
                self.download(web.url)
            self.assertFalse((self.raw / '360_v2.zip').exists())
            self.assertFalse((self.raw / '360_v2.zip.part').exists())    # downloaded again from the start
            self.assertEqual(self.download(web.url)['fetched'], 1)
        self.assertEqual((self.raw / '360_v2.zip').read_bytes(), self.body)

    def test_the_md5_a_storage_server_declares_is_checked(self):
        import base64
        good = base64.b64encode(hashlib.md5(self.body).digest()).decode()
        with ShortServer(self.body, cut=len(self.body), md5=good) as web:
            self.assertEqual(self.download(web.url)['fetched'], 1)
        (self.raw / '360_v2.zip').unlink()
        wrong = base64.b64encode(hashlib.md5(b'other').digest()).decode()
        with ShortServer(self.body, cut=len(self.body), md5=wrong) as web:
            with self.assertRaisesRegex(batch.IncompleteDownload, 'x-goog-hash'):
                self.download(web.url)
        self.assertFalse((self.raw / '360_v2.zip').exists())
        self.assertFalse((self.raw / '360_v2.zip.part').exists())        # downloaded again from the start


class CaseSourcesTest(unittest.TestCase):
    def test_a_url_that_is_not_one_url_is_left_to_the_operator_and_the_rest_are_fetched(self):
        body = b'{"0": {}}'
        with ServedFiles({'/data/add_att.json': ('application/json', body)}) as web, \
                tempfile.TemporaryDirectory() as raw, tempfile.TemporaryDirectory() as cache, \
                patch.dict('os.environ', {'NO_PROXY': '127.0.0.1', 'no_proxy': '127.0.0.1', 'ABENCH_DOWNLOAD_CACHE': cache}):
            two = {'name': 'COCO 2014 images', 'url': web.url + '/zips/train2014.zip and val2014.zip',
                   'note': 'unzip to RAW/coco/train2014 and RAW/coco/val2014'}
            after = {'name': 'sugar-crepe/add_att.json', 'raw_path': 'sugar-crepe/add_att.json', 'size': str(len(body)),
                     'url': web.url + '/data/add_att.json'}
            self.assertEqual(batch.downloads(two), [])
            with patch.object(batch, 'sources', return_value=[two, after]):
                got = batch.download('T-MM-004', Path(raw))
            self.assertEqual((got['files'], got['fetched']), (1, 1))
            self.assertEqual(len(got['manual']), 1)
            self.assertIn('is not a single URL', got['manual'][0])
            self.assertIn('RAW/coco/train2014', got['manual'][0])
            self.assertEqual((Path(raw) / 'sugar-crepe/add_att.json').read_bytes(), body)

    def test_t_mm_004_downloads_the_files_its_freeze_reads(self):
        from prepare import t_mm_004
        plan = dict((path, url) for source in batch.sources('T-MM-004') for url, path in batch.downloads(source))
        for subset in t_mm_004.SUBSETS:                    # build() reads RAW/sugar-crepe/<subset>.json
            self.assertEqual(plan[f'sugar-crepe/{subset}.json'],
                             f'https://raw.githubusercontent.com/RAIVNLab/sugar-crepe/{t_mm_004.SUGAR_COMMIT}/data/{subset}.json')
        self.assertFalse([path for path in plan if path.startswith('coco/')])    # the COCO zips stay manual
        self.assertIn('dinov2-small/model.safetensors', plan)


class IcSpdPreparationTest(unittest.TestCase):
    """IC-SPD-001 is prepared through tools/prepare/run.py by its own module, with the files of its first release."""

    def test_module_freezes_the_files_of_the_first_release(self):
        from prepare import ic_spd_001, run
        self.assertEqual(batch.sources('IC-SPD-001'), ic_spd_001.SOURCES)
        with tempfile.TemporaryDirectory() as d, patch.object(run, 'ROOT', Path(d)):
            key = Path(d) / 'key'
            key.write_text('ab' * 32)
            lock = run.freeze('IC-SPD-001', ic_spd_001.synthetic(300), key, True)
            self.assertTrue((Path(d) / 'sandbox/hidden/IC-SPD-001/test.npz.enc').is_file())
        self.assertEqual([(e['path'], e['keys']) for e in lock['public']],
                         [('sandbox/data/IC-SPD-001/train.npz', ['dev_idx', 'x', 'y'])])
        self.assertEqual((lock['hidden']['path'], lock['hidden']['keys']),
                         ('sandbox/hidden/IC-SPD-001/test.npz.enc', ['src', 'x', 'y']))

    def test_the_other_cifar_cases_and_the_former_script_still_read_it(self):
        import prepare_ic_spd
        from prepare import ic_aug_003, t_opt_002
        self.assertEqual(len(prepare_ic_spd.synthetic(300)), 7)          # the arrays, as the script returned them
        for module in (ic_aug_003, t_opt_002):
            self.assertIn('train.npz', module.synthetic(300).public)


class FreezeRetryTest(unittest.TestCase):
    def test_missing_raw_paths_are_read_from_errors_and_linked_to_downloaded_files(self):
        text = ("FileNotFoundError: [Errno 2] No such file or directory: '/raw/gowalla/train.txt'\n"
                "SystemExit: raw file missing: /raw/ETT-small/ETTh1.csv\n"
                "source verification failed for ['esm2/config.json', 'vocab.json']")
        self.assertEqual(batch.missing_paths(text), ['/raw/gowalla/train.txt', '/raw/ETT-small/ETTh1.csv',
                                                     'esm2/config.json', 'vocab.json'])
        with tempfile.TemporaryDirectory() as d:
            raw = Path(d)
            (raw / 'train.txt').write_text('0 1\n')
            (raw / 'models' / 'tok').mkdir(parents=True)
            self.assertTrue(batch._link_missing(raw, str(raw / 'gowalla' / 'train.txt')))
            self.assertEqual((raw / 'gowalla' / 'train.txt').read_text(), '0 1\n')
            self.assertTrue(batch._link_missing(raw, 'cache/tok'))                           # a directory
            self.assertTrue((raw / 'cache' / 'tok').is_dir())
            self.assertFalse(batch._link_missing(raw, '/elsewhere/train.txt'))               # outside raw
            self.assertFalse(batch._link_missing(raw, 'absent.bin'))                         # nothing to link
            (raw / 'other').mkdir()
            (raw / 'other' / 'x.csv').write_text('a')
            (raw / 'x.csv').write_text('b')
            self.assertFalse(batch._link_missing(raw, 'y/x.csv'))                            # ambiguous


class PrepareFlowTest(unittest.TestCase):
    def test_each_case_stops_at_its_first_operator_step_and_the_rest_continue(self):
        rows = [{'id': 'A-1', 'category': 'llm_opt'}, {'id': 'B-1', 'category': 'cv'}, {'id': 'C-1', 'category': 'pro'}]
        calls = []

        def freeze(case, *args, **kwargs):
            calls.append(('freeze', case))
            if case == 'B-1':
                raise batch.Manual('freeze failed: raw file missing')

        def calibrate(case, *args, **kwargs):
            calls.append(('calibrate', case))
            if case == 'C-1':
                raise RuntimeError('docker gone')
            return {'verdict': 'evaluated'}
        with patch.object(batch, 'download', return_value={'files': 1, 'fetched': 0, 'manual': []}), \
                patch.object(batch, 'frozen', return_value=False), patch.object(batch, 'freeze', side_effect=freeze), \
                patch.object(batch, 'active', side_effect=lambda case: False), \
                patch.object(batch, 'calibrate', side_effect=calibrate), patch.object(batch, 'activate', return_value='activated'):
            out = batch.prepare(rows, Path('/raw'), Path('/key'), log=lambda line: None)
        self.assertEqual([r['status'] for r in out], ['done', 'needs operator', 'failed'])
        self.assertEqual(out[0]['steps']['activate'], 'activated')
        self.assertNotIn(('calibrate', 'B-1'), calls)
        self.assertIn('docker gone', out[2]['reason'])

    def test_calibrations_share_the_listed_gpus_one_case_each(self):
        import threading, time
        rows = [{'id': f'G-{i}', 'gpu': True} for i in range(4)] + [{'id': 'C-1', 'gpu': False}]
        lock, busy, peak, seen = threading.Lock(), {}, {}, {}

        def calibrate(case, row, key, run_id, gpu, nonreference):
            with lock:
                busy[gpu] = busy.get(gpu, 0) + 1
                peak[gpu] = max(peak.get(gpu, 0), busy[gpu])
                seen[case] = gpu
            time.sleep(0.05)
            with lock:
                busy[gpu] -= 1
            return {'verdict': 'evaluated'}
        with patch.object(batch, 'download', return_value={'files': 0, 'fetched': 0, 'manual': []}), \
                patch.object(batch, 'frozen', return_value=True), patch.object(batch, 'active', return_value=False), \
                patch.object(batch, 'needs_gpu', side_effect=lambda case, row: row['gpu']), \
                patch.object(batch, 'calibrate', side_effect=calibrate), patch.object(batch, 'activate', return_value='activated'):
            out = batch.prepare(rows, Path('/raw'), Path('/key'), gpus='1,2', jobs=4, log=lambda line: None)
        self.assertEqual([r['case'] for r in out], [r['id'] for r in rows])          # order kept
        self.assertTrue(all(r['status'] == 'done' for r in out))
        self.assertEqual({seen[f'G-{i}'] for i in range(4)}, {'1', '2'})
        self.assertIsNone(seen['C-1'])                                            # CPU calibration takes no GPU
        self.assertEqual({g: n for g, n in peak.items() if g}, {'1': 1, '2': 1})   # never two cases on one GPU

    def test_frozen_active_cases_still_validate_the_requested_calibration(self):
        with patch.object(batch, 'download', return_value={'files': 2, 'fetched': 0, 'manual': []}), \
                patch.object(batch, 'frozen', return_value=True), patch.object(batch, 'active', return_value=True), \
                patch.object(batch, 'freeze') as freeze, \
                patch.object(batch, 'calibrate', return_value={'verdict': 'evaluated'}) as calibrate, \
                patch.object(batch, 'activate', return_value='already active'):
            out = batch.prepare([{'id': 'A-1'}], Path('/raw'), Path('/key'), log=lambda line: None)
        freeze.assert_not_called()
        calibrate.assert_called_once()
        self.assertEqual(out[0]['steps'], {'download': {'files': 2, 'fetched': 0, 'manual': []}, 'freeze': 'already frozen',
                                           'calibrate': {'verdict': 'evaluated', 'reference_calibration': 'passed',
                                                         'run_id': 'ojcal-prepare'}, 'activate': 'already active'})

    def test_activation_waits_for_a_tuned_baseline(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'cases' / 'B-OPT-004' / 'case').mkdir(parents=True)
            lock = root / 'cases' / 'B-OPT-004' / 'case' / 'data_lock.yaml'
            lock.write_text('activation: awaiting_data\nsynthetic: false\n')
            (root / 'verify.csv').write_text('case_id,baseline_tuned\nB-OPT-004,pending\n')
            with patch.object(batch, 'ROOT', root):
                with self.assertRaisesRegex(batch.Manual, 'baseline not tuned'):
                    batch.activate('B-OPT-004')
                self.assertIn('awaiting_data', lock.read_text())
                lock.write_text('activation: active\n')
                with self.assertRaisesRegex(batch.Manual, 'baseline not tuned'):
                    batch.activate('B-OPT-004')


class ActivationPolicyTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.case = 'B-OPT-001'
        self.lock = self.root / 'cases' / self.case / 'case/data_lock.yaml'
        self.lock.parent.mkdir(parents=True)
        self.lock.write_text('activation: awaiting_data\nsynthetic: false\n')
        (self.root / 'verify.csv').write_text(f'case_id,baseline_tuned\n{self.case},done\n')
        self.directory = self.root / 'runs/oracle/llm_opt' / self.case / 'chosen-run'
        for target, value in (('ROOT', self.root), ('calibration_dir', lambda *args: self.directory)):
            mock = patch.object(batch, target, value)
            mock.start()
            self.addCleanup(mock.stop)

    def test_missing_calibration_blocks_inactive_and_already_active_locks(self):
        for activation in ('awaiting_data', 'active'):
            with self.subTest(activation=activation):
                self.lock.write_text(f'activation: {activation}\nsynthetic: false\n')
                before = self.lock.read_bytes()
                with self.assertRaisesRegex(batch.Manual, 'reference calibration failed'):
                    batch.activate(self.case, 'chosen-run')
                self.assertEqual(self.lock.read_bytes(), before)

    def test_activation_publishes_passed_run_attestation_and_rechecks_active_state(self):
        accepted = {'status': 'passed', 'run_id': 'chosen-run', 'evaluation_sha256': 'a' * 64}
        with patch.object(batch, 'require_calibration', return_value=accepted) as verify, \
                patch.object(batch.subprocess, 'run'):
            self.assertEqual(batch.activate(self.case, 'chosen-run'), 'activated')
            data = yaml.safe_load(self.lock.read_text())
            self.assertEqual(data['activation'], 'active')
            self.assertEqual(data['calibration'], accepted)
            self.assertEqual(batch.activate(self.case, 'chosen-run'), 'already active')
        self.assertEqual(verify.call_count, 2)
        verify.assert_called_with(self.case, 'chosen-run')

    def test_cached_evaluated_but_failed_run_is_never_reused_or_overwritten(self):
        self.directory.mkdir(parents=True)
        path = self.directory / 'evaluation.json'
        path.write_text(json.dumps({'verdict': 'evaluated', 'metrics': {'valid': False}}))
        before = path.read_bytes()
        with patch.object(batch, 'require_calibration', side_effect=batch.Manual('failed gate diverged')), \
                patch.object(batch.subprocess, 'run') as execute:
            with self.assertRaisesRegex(batch.Manual, 'failed gate diverged'):
                batch.calibrate(self.case, {}, Path('/key'), 'chosen-run', None, False)
            execute.assert_not_called()
        self.assertEqual(path.read_bytes(), before)

    def test_activate_only_flow_passes_explicit_run_id(self):
        with patch.object(batch, 'activate', return_value='activated') as activate:
            result = batch.prepare([{'id': self.case}], Path('/raw'), Path('/key'),
                                   steps=('activate',), run_id='chosen-run', log=lambda line: None)
        activate.assert_called_once_with(self.case, 'chosen-run')
        self.assertEqual(result[0]['status'], 'done')

    def test_lower_level_activate_uses_shared_policy(self):
        from prepare import batch as packaged_batch, run
        with patch.object(run, 'ROOT', self.root), patch.object(run, 'module_for'), \
                patch.object(sys, 'argv', ['run.py', '--case', self.case, '--activate', '--run-id', 'chosen-run']), \
                patch.object(packaged_batch, 'activate', side_effect=packaged_batch.Manual('failed gate')) as activate:
            with self.assertRaisesRegex(SystemExit, 'failed gate'):
                run.main()
        activate.assert_called_once_with(self.case, 'chosen-run')

    def test_prepare_cli_reports_incomplete_calibration_with_nonzero_exit(self):
        import abench
        for status, expected in (('done', 0), ('needs operator', 1), ('failed', 1)):
            with self.subTest(status=status), patch.object(abench, 'selected', return_value=([], 'test')), \
                    patch.object(abench, 'emit'), \
                    patch.object(batch, 'prepare', return_value=[{'case': self.case, 'status': status, 'reason': 'gate'}]):
                self.assertEqual(abench.prepare_command(['--raw-root', str(self.root), '--steps', 'activate']), expected)


if __name__ == '__main__':
    unittest.main()
