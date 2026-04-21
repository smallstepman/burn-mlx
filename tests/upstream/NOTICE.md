Tests under this directory are vendored from
https://github.com/tracel-ai/burn commit e6425da0855401a12a07509a1cf14a2915b07947
(tag: burn-0.21.0-pre.3) under the Apache-2.0 / MIT dual license.

Only crates/burn-backend-tests/tests/{common, tensor, tensor.rs, tensor_f16.rs}
was imported. Modifications: common/backend.rs rewritten to target
burn_mlx_local::Mlx instead of burn_dispatch::Dispatch.
