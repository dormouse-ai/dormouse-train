# Security

## Supported versions

`0.2.x` receives security fixes. Older tags are not supported.

## Reporting a vulnerability

Do not open a public issue. Email `arseniydernovski@waifu.club` with:

- the affected version or commit,
- a minimal reproduction,
- the impact you can demonstrate.

We aim to acknowledge within 7 days and to coordinate disclosure before a public write-up.

## Notes for users

- `ckpt.pt` loads with `torch.load(..., weights_only=True)`. The config travels as plain
  data. A checkpoint is still a binary artifact: only load files you trust.
- Configs and token bins are parsed as data, but a config can point at arbitrary paths. Do
  not run a config or a data directory you did not choose.
- The fused Triton path is optional. Without `dormouse-kernels` the engine uses the eager
  implementation.
- Training logs and journals can contain corpus text. Treat them as untrusted input.
