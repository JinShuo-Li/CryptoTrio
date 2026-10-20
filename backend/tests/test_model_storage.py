"""Check legitimate offload placeholders and reject missing backing storage."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from model_storage import check_parameter_storage


def tensor(meta=False, shape=(3, 2)):
    return SimpleNamespace(is_meta=meta, shape=shape, dtype='bf16')


class Model:
    def __init__(self, parameter, hook=None):
        self.parameter = parameter
        self.layer = SimpleNamespace(_hf_hook=hook)

    def named_parameters(self):
        return [('layer.weight', self.parameter)]

    def get_submodule(self, name):
        return self.layer


class ModelStorageTests(unittest.TestCase):
    def test_resident_parameter(self):
        self.assertEqual(check_parameter_storage(Model(tensor())), [])

    def test_cpu_backed_meta_with_sequential_hook(self):
        offload = SimpleNamespace(offload=True, weights_map={'weight': tensor()})
        hook = SimpleNamespace(hooks=[SimpleNamespace(offload=False), offload])
        self.assertEqual(check_parameter_storage(Model(tensor(True), hook)), ['layer.weight'])

    def test_unbacked_meta_is_rejected(self):
        for weights in (None, {}, {'weight': tensor(True)}, {'weight': tensor(shape=(2, 2))}):
            with self.subTest(weights=weights):
                hook = SimpleNamespace(offload=True, weights_map=weights)
                with self.assertRaisesRegex(RuntimeError, 'no materialized offload backing'):
                    check_parameter_storage(Model(tensor(True), hook))

    def test_inactive_offload_hook_is_not_backing(self):
        hook = SimpleNamespace(offload=False, weights_map={'weight': tensor()})
        with self.assertRaises(RuntimeError):
            check_parameter_storage(Model(tensor(True), hook))
