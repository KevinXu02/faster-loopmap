from contextlib import ExitStack

import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

from faster_loopmap import head, hybrid
from faster_loopmap.attention import override


def test_restore_after_failure():
    class Module:
        def forward(self):
            return 1

    m = Module()
    with pytest.raises(RuntimeError), ExitStack() as stack:
        override(stack, m, "forward", lambda: 2)
        assert m.forward() == 2
        raise RuntimeError
    assert m.forward() == 1
    assert "forward" not in vars(m)


@pytest.mark.parametrize("layer", [1, 12, 21])
def test_mass_constant_patches(layer):
    torch.manual_seed(42)
    q = torch.randn(1, 16, 4 * 21, 8)

    def kv():
        anchors = torch.randn(1, 16, 4, 3, 8)
        patches = torch.randn(1, 16, 4, 1, 8).expand(-1, -1, -1, 18, -1)
        return torch.cat((anchors, patches), 3).flatten(2, 3)

    k, v = kv(), kv()
    y = head.make()(q, k, v, layer=layer, frames=4, special=3, grid_hw=(3, 6))
    torch.testing.assert_close(y, sdpa(q, k, v), rtol=1e-5, atol=2e-6)


def test_protected_heads_and_queries():
    q, k, v = torch.randn(3, 1, 16, 4 * 66, 8)
    meta = dict(layer=15, frames=4, special=2, grid_hw=(8, 8))
    dense = sdpa(q, k, v)
    out = head.make()(q, k, v, **meta)
    full = list(head._PROTECT[15])
    torch.testing.assert_close(out[:, full], dense[:, full])
    torch.testing.assert_close(
        out.unflatten(2, (4, 66))[:, :, :, :2],
        dense.unflatten(2, (4, 66))[:, :, :, :2],
    )
    assert not torch.equal(out, dense)
    torch.testing.assert_close(hybrid.attend(q, k, v, **meta), dense)
