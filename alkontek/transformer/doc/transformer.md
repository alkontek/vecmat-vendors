# Transformer features

Feature module for [Vecmat](https://github.com/alkavan/vecmat) `0.5.x`.
Loaded as `alkontek/transformer`. It does not register a backend or a width.

`vm_swiglu`, `vm_rope`, and `vm_attention` are scalar. `VECMAT_SYMBOL` pastes
the `32` or `64` suffix. There is no core alias. No CUDA and no NEON.

```bash
cmake -S vecmat -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DVECMAT_MODULES="alkontek/transformer" \
  -DVECMAT_MODULES_PATH=../vecmat-vendors \
  -DVECMAT_BUILD_TESTS=ON \
  -DVECMAT_INSTALL=OFF
cmake --build build --parallel --target vecmat_tests
./build/test/vecmat_tests
```

Point `vecmat` at `0.5.x-dev`. The library ABI is `BOTH`.
`-DVECMAT_USE_F64=ON` runs the same tests against the `64` symbols.

## SwiGLU

`vm_swiglu` writes `SiLU(gate) * up` for `n` elements. The SiLU value is not
stored. The step matches `vm_array_silu`:

```
y = (gate * (1 / (1 + exp(-gate)))) * up
```

`y` may exactly alias `gate` or `up`. A null pointer or `n <= 0` returns
false and does not write.

## RoPE

`vm_rope` rotates Q and K in place. Pair index `i` with `i + head_dim/2`.
That is the Llama half-split, not the interleaved `(2i, 2i+1)` layout.

`rotary_dim` is an even prefix of the even `head_dim`. The number of pairs
is `rotary_dim/2`. The offset stays `head_dim/2` when the prefix is shorter
than the head. Indexes that are not in a pair are left unchanged.

```
inv = base ^ (-2 * i / rotary_dim)
ang = (position + t) * inv
x[i]              = x[i] * cos(ang) - x[i + head_dim/2] * sin(ang)
x[i + head_dim/2] = x[i + head_dim/2] * cos(ang) + x[i] * sin(ang)
```

Panels are `[heads, seq, head_dim]`, tightly packed. Q has
`n_kv_heads * groups` heads. K has `n_kv_heads` heads. Token `t` uses
position `position + t`. `groups` is the same count `vm_attention` uses.

## Attention

`vm_attention` is square causal grouped-query attention. Query head `h`
reads KV head `h / groups`. The score scale is `1 / sqrt(head_dim)`.
The mask is `seq` by `seq`. The function calls `vm_gemm` and
`vm_softmax_causal`, and keeps one `seq` by `seq` temporary. Callers do
not pass or receive the scores. There is no KV-cache type: pass the K and
V to read.

```
scores = (1 / sqrt(head_dim)) * Q * K^T
out    = causal_softmax(scores) * V
```

A null pointer, a non-positive size, or a failed allocation returns false
and does not write `out`.
