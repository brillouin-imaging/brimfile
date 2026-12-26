// Mechanical RPC driver: loads a real Pyodide runtime in Node with Pyodide's
// native `zarr` package, mounts the brimfile source tree (and optionally a host
// fixture directory) into Pyodide, and executes a list of operations via JSPI
// (`callPromising`). All assertions live in Python
// (`tests/test_file_abstraction_pyodide.py`); this script only executes
// operations and reports raw JSON results/errors.
//
// Usage: node pyodide_driver.mjs <path-to-repo-src>
// Input (stdin): {"mount_dir": "..." | null, "target_path": "..." | null, "ops": [...]}
// Output (stdout): <<<RESULT>>>\n[{"ok": true, "value": ...} | {"ok": false, "error": "..."}]

import { readFileSync } from 'node:fs';

const [repoSrcPath] = process.argv.slice(2);
if (!repoSrcPath) {
  console.error('Usage: node pyodide_driver.mjs <path-to-repo-src>');
  process.exit(2);
}

const { loadPyodide } = await import('pyodide');

async function main() {
  const input = JSON.parse(readFileSync(0, 'utf-8'));
  const {
    mount_dir: mountDir = null,
    target_path: targetPath = null,
    ops = [],
    mode = 'jspi',
  } = input;

  const pyodide = await loadPyodide({
    // keep stdout clean for our own JSON-on-stdout protocol below
    stdout: (msg) => process.stderr.write(msg + '\n'),
    stderr: (msg) => process.stderr.write(msg + '\n'),
  });
  await pyodide.loadPackage(['numpy', 'zarr']);
  pyodide.mountNodeFS('/repo_src', repoSrcPath);
  if (mountDir) {
    pyodide.mountNodeFS('/data', mountDir);
  }
  pyodide.globals.set('input_json', JSON.stringify({ target_path: targetPath, ops }));

  if (mode === 'async_no_jspi') {
    // Plain async execution via pyodide.runPythonAsync — NO JSPI / callPromising!
    // Mirrors brim-validator's Web Worker contract (works in Safari/WebKit as well as Chrome/Firefox).
    const resultsJson = await pyodide.runPythonAsync(`
import os
os.environ['BRIMFILE_IMPORT_VALIDATION_ONLY'] = '1'

import sys
if '/repo_src' not in sys.path:
    sys.path.insert(0, '/repo_src')

import json
import zarr.core.sync
import pyodide.ffi

def _forbid_sync(*args, **kwargs):
    raise AssertionError('sync()/JSPI must not be called in async_no_jspi mode')

zarr.core.sync.sync = _forbid_sync
if hasattr(pyodide.ffi, 'run_sync'):
    pyodide.ffi.run_sync = _forbid_sync

from brimfile import __version__
from brimfile.validation import validate_file_async

_forbidden_before_run = [
    'brimfile.file_abstraction',
    'brimfile.utils',
    'brimfile.metadata.main',
    'brimfile.subtypes.utils',
    'brimfile.file',
    'brimfile.data',
    'brimfile.analysis_results',
    'brimfile.calibration',
]
_loaded_before_run = [m for m in _forbidden_before_run if m in sys.modules]

_payload = json.loads(input_json)
_results = []
for _op in _payload['ops']:
    try:
        _path = _op.get('path', _payload['target_path'])
        _store_type = _op.get('store_type', None)
        _errs = await validate_file_async(_path, store_type=_store_type)
        _results.append({
            'ok': True,
            'value': {
                'version': __version__,
                'loaded_before_run': _loaded_before_run,
                'loaded_after_run': [
                    m for m in (
                        'brimfile.file',
                        'brimfile.data',
                        'brimfile.analysis_results',
                        'brimfile.calibration',
                        'brimfile.metadata.main',
                        'brimfile.subtypes.utils',
                    )
                    if m in sys.modules
                ],
                'errors': [
                    {
                        'level': e.level.value,
                        'type': e.type.value,
                        'path': e.path,
                        'message': e.message,
                    }
                    for e in _errs
                ],
            },
        })
    except Exception as _e:
        _results.append({'ok': False, 'error': f'{type(_e).__name__}: {_e}'})

json.dumps(_results)
`);
    process.stdout.write('<<<RESULT>>>\n' + resultsJson);
    return;
  }

  const runner = await pyodide.runPythonAsync(`
import sys
if '/repo_src' not in sys.path:
    sys.path.insert(0, '/repo_src')

import json
import tempfile
import warnings
import numpy as np
import pyodide
import zarr
import brimfile as brim
from brimfile.file_abstraction import (
    FileAbstraction,
    StoreType,
    _AbstractFile,
    _async_getitem,
    sync,
)
from brimfile.validation.json_descriptor import generate_json_descriptor


def _run_ops():
    payload = json.loads(input_json)
    target_path = payload['target_path']
    ops = payload['ops']
    results = []
    af = None
    open_warnings = []

    if target_path is not None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            af = _AbstractFile(target_path, mode='r')
        open_warnings = [str(w.message) for w in caught]

    try:
        for op in ops:
            target = op.get('target', 'abstract_file')
            method = op.get('method')
            args = op.get('args', [])
            post = op.get('post')
            try:
                if target == 'abstract_file':
                    assert af is not None, 'target_path must be set for abstract_file ops'
                    fn = getattr(af, method)
                    res = fn(*args)
                    if hasattr(res, '__await__'):
                        res = sync(res)
                    if post == 'to_list':
                        data = sync(_async_getitem(res, Ellipsis))
                        res = np.asarray(data).tolist()
                    elif post == 'dtype_and_list':
                        slice_arg = op.get('slice')
                        if slice_arg is None:
                            idx = Ellipsis
                        else:
                            idx = tuple(
                                slice(*s) if isinstance(s, list) else s
                                for s in slice_arg
                            )
                        data = sync(_async_getitem(res, idx))
                        arr = np.asarray(data)
                        res = {
                            'dtype': str(arr.dtype),
                            'shape': list(res.shape),
                            'shape_is_tuple': isinstance(res.shape, tuple),
                            'values': arr.tolist(),
                        }
                    elif post == 'shape':
                        res = list(res.shape)
                    elif post == 'list':
                        res = list(res)
                    elif post == 'sorted_list':
                        res = sorted(list(res))
                elif target == 'pyodide_version':
                    res = {
                        'pyodide': pyodide.__version__,
                        'zarr': zarr.__version__,
                    }
                elif target == 'open_warnings':
                    res = list(open_warnings)
                elif target == 'store_info':
                    assert af is not None
                    res = {
                        'store_type': type(af._store).__name__,
                        'size_empty': sync(af._store.getsize_prefix('')),
                        'size_slash': sync(af._store.getsize_prefix('/')),
                        'member_count': sync(af._root.info_complete())._count_members,
                    }
                elif target == 'brim_file_workflow':
                    path = op.get('path', target_path)
                    coord = tuple(op.get('coord', [0, 0, 0]))
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always')
                        bf = brim.File(path, mode='r')
                    s3_warns = [str(w.message) for w in caught if 's3fs' in str(w.message).lower()]
                    try:
                        val_errs = bf.validate()
                        dgs = bf.list_data_groups(retrieve_custom_name=True)
                        d = bf.get_data(0)
                        md = d.get_metadata()
                        all_md = md.all_to_dict(validate=True, include_missing=True)
                        spec, *_ = d.get_spectrum_in_image(coord)
                        psd_map = d.get_PSD_as_spatial_map()
                        ar = d.get_analysis_results(0)
                        img, px = ar.get_image(
                            brim.AnalysisResults.Quantity.Shift,
                            brim.AnalysisResults.PeakType.average,
                        )
                        all_q = ar.get_all_quantities_in_image(coord)
                        has_cal = False
                        try:
                            cal = d.get_calibration()
                            cal.get_spectrum_at_coor(coord)
                            has_cal = True
                        except ValueError:
                            pass
                        group_info = sync(bf._file._root.info_complete())
                        size_slash = sync(bf._file._store.getsize_prefix('/'))
                        desc = generate_json_descriptor(bf._file)
                    finally:
                        bf.close()
                    res = {
                        'data_groups': dgs,
                        'shift_shape': list(img.shape),
                        'spec_len': len(spec),
                        'quantities': sorted(all_q.keys()),
                        'has_calibration': has_cal,
                        'validation_error_count': len(val_errs),
                        'member_count': group_info._count_members,
                        'size_slash': size_slash,
                        'json_desc_len': len(desc),
                        's3fs_warnings': s3_warns,
                        'metadata_keys': sorted(all_md.keys()),
                    }
                elif target == 'write_and_read_codecs':
                    with tempfile.TemporaryDirectory() as tmp:
                        zpath = f'{tmp}/codecs.brim.zarr'
                        f_new = brim.File.create(zpath, store_type=StoreType.AUTO)
                        data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
                        grp = sync(f_new._file.create_group('codecs'))
                        codecs = {
                            'none': FileAbstraction.Compression(FileAbstraction.Compression.NONE),
                            'default': FileAbstraction.Compression(FileAbstraction.Compression.DEFAULT),
                            'zlib': FileAbstraction.Compression(FileAbstraction.Compression.ZLIB, level=1),
                            'blosc': FileAbstraction.Compression(FileAbstraction.Compression.BLOSC),
                            'gzip': FileAbstraction.Compression(FileAbstraction.Compression.GZIP, level=3),
                            'zstd': FileAbstraction.Compression(FileAbstraction.Compression.ZSTD, level=3),
                        }
                        for cname, comp in codecs.items():
                            sync(f_new._file.create_dataset(grp, cname, data, chunk_size=(1, 3, 4), compression=comp))
                        f_new.close()

                        f_read = brim.File(zpath, mode='r')
                        verified = {}
                        for cname in codecs:
                            ds = sync(f_read._file.open_dataset(f'codecs/{cname}'))
                            verified[cname] = bool(np.array_equal(np.asarray(ds), data))
                        f_read.close()
                        res = verified
                elif target == 'memory_store_workflow':
                    store = zarr.storage.MemoryStore()
                    f_mem = brim.File.create(store)
                    psd = np.arange(16, dtype=np.float32).reshape(1, 2, 2, 4)
                    freq = np.linspace(6.0, 9.0, 4)
                    f_mem.create_data_group(psd, freq, (None, 0.5, 0.4), name='mem_group')
                    f_mem.close()

                    f_open = brim.File(store, mode='r')
                    dgs = f_open.list_data_groups(retrieve_custom_name=True)
                    spec, *_ = f_open.get_data(0).get_spectrum_in_image((0, 1, 1))
                    f_open.close()
                    res = {
                        'data_groups': dgs,
                        'spec': np.asarray(spec).tolist(),
                    }
                else:
                    raise ValueError(f'Unknown target: {target}')
                results.append({'ok': True, 'value': res})
            except Exception as e:
                results.append({'ok': False, 'error': f'{type(e).__name__}: {e}'})
    finally:
        if af is not None:
            af.close()

    return json.dumps(results)


_run_ops
`);

  // Invoke synchronously via JSPI `callPromising` — matching Panel / BrimView worker callbacks.
  const resultsJson = await runner.callPromising();
  runner.destroy();
  process.stdout.write('<<<RESULT>>>\n' + resultsJson);
}

main().catch((err) => {
  process.stderr.write(String((err && err.stack) || err) + '\n');
  process.exit(1);
});
