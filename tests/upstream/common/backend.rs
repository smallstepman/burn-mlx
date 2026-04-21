use ctor::ctor;
use super::{FloatElem, IntElem};

pub type TestBackend = burn_mlx_local::Mlx;

#[ctor]
fn init_device_settings() {
    let device = <TestBackend as burn_tensor::backend::Backend>::Device::default();
    burn_tensor::set_default_dtypes::<TestBackend>(
        &device,
        <FloatElem as burn_tensor::Element>::dtype(),
        <IntElem as burn_tensor::Element>::dtype(),
    )
    .unwrap();
}

#[allow(unused)]
pub mod prelude {
    pub use burn_tensor::Tensor;
    use super::*;
    pub type TestTensor<const D: usize> = Tensor<TestBackend, D>;
    pub type TestTensorInt<const D: usize> = Tensor<TestBackend, D, burn_tensor::Int>;
    pub type TestTensorBool<const D: usize> = Tensor<TestBackend, D, burn_tensor::Bool>;
}

#[allow(unused)]
pub use prelude::*;
