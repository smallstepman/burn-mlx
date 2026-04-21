//! Integer tensor operations for MLX backend.

use burn_tensor::{
    backend::ExecutionError, ops::IntTensorOps, BoolDType, Distribution, FloatDType, IntDType,
    Scalar, Shape, Slice, TensorData,
};
use mlx_rs::ops::indexing::{argmax_axis, argmin_axis, take_along_axis, take_axis};
use mlx_rs::Array;

use crate::backend::{Mlx, MlxTensorPrimitive};
use crate::device::MlxDevice;
use crate::element::FloatMlxElement;

impl<F: FloatMlxElement> IntTensorOps<Self> for Mlx<F> {
    fn int_from_data(data: TensorData, device: &MlxDevice) -> MlxTensorPrimitive {
        let mlx_device = device.to_mlx_device();
        mlx_rs::Device::set_default(&mlx_device);

        let shape: Vec<i32> = data.shape.iter().map(|&s| s as i32).collect();
        let values: Vec<i32> = data.to_vec().expect("Failed to convert data to i32 vec");
        let array = Array::from_slice(&values, &shape);

        MlxTensorPrimitive::new(array)
    }

    async fn int_into_data(tensor: MlxTensorPrimitive) -> Result<TensorData, ExecutionError> {
        let shape = tensor.shape().to_vec();
        let contiguous = crate::mlx_shims::contiguous(&tensor.array).expect("Failed to make contiguous");
        contiguous.eval().expect("Failed to evaluate tensor");
        let data: Vec<i32> = contiguous.as_slice().to_vec();
        Ok(TensorData::new(data, shape))
    }

    fn int_device(_tensor: &MlxTensorPrimitive) -> MlxDevice {
        MlxDevice::Gpu
    }

    fn int_to_device(tensor: MlxTensorPrimitive, device: &MlxDevice) -> MlxTensorPrimitive {
        let _ = device;
        tensor
    }

    fn int_empty(shape: Shape, device: &MlxDevice, _dtype: IntDType) -> MlxTensorPrimitive {
        let mlx_device = device.to_mlx_device();
        mlx_rs::Device::set_default(&mlx_device);
        let shape_i32: Vec<i32> = shape.iter().map(|&s| s as i32).collect();
        let array = Array::zeros::<i32>(&shape_i32).expect("Failed to create empty int array");
        MlxTensorPrimitive::new(array)
    }

    fn int_zeros(shape: Shape, device: &MlxDevice, dtype: IntDType) -> MlxTensorPrimitive {
        Self::int_empty(shape, device, dtype)
    }

    fn int_ones(shape: Shape, device: &MlxDevice, _dtype: IntDType) -> MlxTensorPrimitive {
        let mlx_device = device.to_mlx_device();
        mlx_rs::Device::set_default(&mlx_device);
        let shape_i32: Vec<i32> = shape.iter().map(|&s| s as i32).collect();
        let array = Array::ones::<i32>(&shape_i32).expect("Failed to create ones int array");
        MlxTensorPrimitive::new(array)
    }

    fn int_random(
        shape: Shape,
        distribution: Distribution,
        device: &MlxDevice,
        _dtype: IntDType,
    ) -> MlxTensorPrimitive {
        let mlx_device = device.to_mlx_device();
        mlx_rs::Device::set_default(&mlx_device);
        let shape_i32: Vec<i32> = shape.iter().map(|&s| s as i32).collect();

        let array = match distribution {
            Distribution::Uniform(low, high) => {
                mlx_rs::random::randint::<i32, i32>(low as i32, high as i32, &shape_i32, None)
                    .expect("Failed to create uniform random int array")
            }
            _ => mlx_rs::random::randint::<i32, i32>(0, 100, &shape_i32, None)
                .expect("Failed to create random int array"),
        };
        MlxTensorPrimitive::new(array)
    }

    fn int_add(lhs: MlxTensorPrimitive, rhs: MlxTensorPrimitive) -> MlxTensorPrimitive {
        let array = mlx_rs::ops::add(&lhs.array, &rhs.array).expect("Failed to add");
        MlxTensorPrimitive::new(array)
    }

    fn int_add_scalar(lhs: MlxTensorPrimitive, rhs: Scalar) -> MlxTensorPrimitive {
        let rhs: i32 = rhs.elem();
        let scalar = Array::from_int(rhs);
        let array = mlx_rs::ops::add(&lhs.array, &scalar).expect("Failed to add scalar");
        MlxTensorPrimitive::new(array)
    }

    fn int_sub(lhs: MlxTensorPrimitive, rhs: MlxTensorPrimitive) -> MlxTensorPrimitive {
        let array = mlx_rs::ops::subtract(&lhs.array, &rhs.array).expect("Failed to subtract");
        MlxTensorPrimitive::new(array)
    }

    fn int_sub_scalar(lhs: MlxTensorPrimitive, rhs: Scalar) -> MlxTensorPrimitive {
        let rhs: i32 = rhs.elem();
        let scalar = Array::from_int(rhs);
        let array = mlx_rs::ops::subtract(&lhs.array, &scalar).expect("Failed to subtract scalar");
        MlxTensorPrimitive::new(array)
    }

    fn int_mul(lhs: MlxTensorPrimitive, rhs: MlxTensorPrimitive) -> MlxTensorPrimitive {
        let array = mlx_rs::ops::multiply(&lhs.array, &rhs.array).expect("Failed to multiply");
        MlxTensorPrimitive::new(array)
    }

    fn int_mul_scalar(lhs: MlxTensorPrimitive, rhs: Scalar) -> MlxTensorPrimitive {
        let rhs: i32 = rhs.elem();
        let scalar = Array::from_int(rhs);
        let array = mlx_rs::ops::multiply(&lhs.array, &scalar).expect("Failed to multiply scalar");
        MlxTensorPrimitive::new(array)
    }

    fn int_div(lhs: MlxTensorPrimitive, rhs: MlxTensorPrimitive) -> MlxTensorPrimitive {
        // MLX divide on integers returns float; cast back to i32 (truncation division)
        let array = mlx_rs::ops::divide(&lhs.array, &rhs.array)
            .expect("Failed to divide")
            .as_type::<i32>()
            .expect("Failed to cast div result to i32");
        MlxTensorPrimitive::new(array)
    }

    fn int_div_scalar(lhs: MlxTensorPrimitive, rhs: Scalar) -> MlxTensorPrimitive {
        let rhs: i32 = rhs.elem();
        let scalar = Array::from_int(rhs);
        // MLX divide on integers returns float; cast back to i32 (truncation division)
        let array = mlx_rs::ops::divide(&lhs.array, &scalar)
            .expect("Failed to divide scalar")
            .as_type::<i32>()
            .expect("Failed to cast div_scalar result to i32");
        MlxTensorPrimitive::new(array)
    }

    fn int_remainder(lhs: MlxTensorPrimitive, rhs: MlxTensorPrimitive) -> MlxTensorPrimitive {
        let array = mlx_rs::ops::remainder(&lhs.array, &rhs.array).expect("Failed to remainder");
        MlxTensorPrimitive::new(array)
    }

    fn int_remainder_scalar(lhs: MlxTensorPrimitive, rhs: Scalar) -> MlxTensorPrimitive {
        let rhs: i32 = rhs.elem();
        let scalar = Array::from_int(rhs);
        let array =
            mlx_rs::ops::remainder(&lhs.array, &scalar).expect("Failed to remainder scalar");
        MlxTensorPrimitive::new(array)
    }

    fn int_neg(tensor: MlxTensorPrimitive) -> MlxTensorPrimitive {
        let array = mlx_rs::ops::negative(&tensor.array).expect("Failed to negate");
        MlxTensorPrimitive::new(array)
    }

    fn int_abs(tensor: MlxTensorPrimitive) -> MlxTensorPrimitive {
        let array = mlx_rs::ops::abs(&tensor.array).expect("Failed to abs");
        MlxTensorPrimitive::new(array)
    }

    fn int_swap_dims(tensor: MlxTensorPrimitive, dim1: usize, dim2: usize) -> MlxTensorPrimitive {
        let ndim = tensor.shape().len();
        let mut axes: Vec<i32> = (0..ndim as i32).collect();
        axes.swap(dim1, dim2);
        let array = mlx_rs::ops::transpose_axes(&tensor.array, &axes).expect("Failed to swap dims");
        MlxTensorPrimitive::new(array)
    }

    fn int_permute(tensor: MlxTensorPrimitive, axes: &[usize]) -> MlxTensorPrimitive {
        let axes_i32: Vec<i32> = axes.iter().map(|&a| a as i32).collect();
        let array =
            mlx_rs::ops::transpose_axes(&tensor.array, &axes_i32).expect("Failed to permute");
        MlxTensorPrimitive::new(array)
    }

    fn int_flip(tensor: MlxTensorPrimitive, axes: &[usize]) -> MlxTensorPrimitive {
        let axes_i32: Vec<i32> = axes.iter().map(|&a| a as i32).collect();
        let array = crate::mlx_shims::flip(&tensor.array, &axes_i32[..]).expect("Failed to flip");
        MlxTensorPrimitive::new(array)
    }

    fn int_reshape(tensor: MlxTensorPrimitive, shape: Shape) -> MlxTensorPrimitive {
        let shape_i32: Vec<i32> = shape.iter().map(|&s| s as i32).collect();
        let array = tensor.array.reshape(&shape_i32).expect("Failed to reshape");
        MlxTensorPrimitive::new(array)
    }

    fn int_slice(tensor: MlxTensorPrimitive, slices: &[Slice]) -> MlxTensorPrimitive {
        let shape = tensor.shape().to_vec();
        let starts: Vec<i32> = slices
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let range = s.to_range(*shape.get(i).unwrap_or(&0));
                range.start as i32
            })
            .collect();
        let stops: Vec<i32> = slices
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let range = s.to_range(*shape.get(i).unwrap_or(&0));
                range.end as i32
            })
            .collect();
        let steps: Vec<i32> = slices.iter().map(|s| s.step() as i32).collect();
        let any_non_unit_step = steps.iter().any(|&s| s != 1);
        let strides_arg = if any_non_unit_step { Some(steps.as_slice()) } else { None };
        let array =
            crate::mlx_shims::slice(&tensor.array, &starts, &stops, strides_arg).expect("Failed to slice");
        MlxTensorPrimitive::new(array)
    }

    fn int_slice_assign(
        tensor: MlxTensorPrimitive,
        slices: &[Slice],
        value: MlxTensorPrimitive,
    ) -> MlxTensorPrimitive {
        let shape = tensor.shape().to_vec();
        let starts: Vec<i32> = slices
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let range = s.to_range(*shape.get(i).unwrap_or(&0));
                range.start as i32
            })
            .collect();
        let stops: Vec<i32> = slices
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let range = s.to_range(*shape.get(i).unwrap_or(&0));
                range.end as i32
            })
            .collect();
        let steps: Vec<i32> = slices.iter().map(|s| s.step() as i32).collect();
        let any_non_unit_step = steps.iter().any(|&s| s != 1);
        let strides_arg = if any_non_unit_step { Some(steps.as_slice()) } else { None };
        let array = crate::mlx_shims::slice_update(&tensor.array, &value.array, &starts, &stops, strides_arg)
            .expect("Failed to slice_assign");
        MlxTensorPrimitive::new(array)
    }

    fn int_mask_where(
        tensor: MlxTensorPrimitive,
        mask: MlxTensorPrimitive,
        value: MlxTensorPrimitive,
    ) -> MlxTensorPrimitive {
        let array = mlx_rs::ops::r#where(&mask.array, &value.array, &tensor.array)
            .expect("Failed to mask_where");
        MlxTensorPrimitive::new(array)
    }

    fn int_mask_fill(
        tensor: MlxTensorPrimitive,
        mask: MlxTensorPrimitive,
        value: Scalar,
    ) -> MlxTensorPrimitive {
        let v: i32 = value.elem();
        let fill_val = Array::from_int(v);
        let fill_broadcast = mlx_rs::ops::broadcast_to(&fill_val, tensor.array.shape())
            .expect("Failed to broadcast");
        let array = mlx_rs::ops::r#where(&mask.array, &fill_broadcast, &tensor.array)
            .expect("Failed to mask_fill");
        MlxTensorPrimitive::new(array)
    }

    fn int_gather(
        dim: usize,
        tensor: MlxTensorPrimitive,
        indices: MlxTensorPrimitive,
    ) -> MlxTensorPrimitive {
        let array =
            take_along_axis(&tensor.array, &indices.array, dim as i32).expect("Failed to gather");
        MlxTensorPrimitive::new(array)
    }

    fn int_scatter_add(
        dim: usize,
        tensor: MlxTensorPrimitive,
        indices: MlxTensorPrimitive,
        value: MlxTensorPrimitive,
    ) -> MlxTensorPrimitive {
        let array = crate::mlx_shims::nd_scatter_add(
            &tensor.array,
            dim,
            &indices.array,
            &value.array,
        )
        .expect("int_scatter_add: nd_scatter_add");
        MlxTensorPrimitive::new(array)
    }

    fn int_select(
        tensor: MlxTensorPrimitive,
        dim: usize,
        indices: MlxTensorPrimitive,
    ) -> MlxTensorPrimitive {
        let array = take_axis(&tensor.array, &indices.array, dim as i32).expect("Failed to select");
        MlxTensorPrimitive::new(array)
    }

    fn int_select_add(
        tensor: MlxTensorPrimitive,
        dim: usize,
        indices: MlxTensorPrimitive,
        value: MlxTensorPrimitive,
    ) -> MlxTensorPrimitive {
        let array = crate::mlx_shims::nd_select_add(
            &tensor.array,
            dim,
            &indices.array,
            &value.array,
        )
        .expect("int_select_add: nd_select_add");
        MlxTensorPrimitive::new(array)
    }

    fn int_equal(
        lhs: MlxTensorPrimitive,
        rhs: MlxTensorPrimitive,
        _out_dtype: BoolDType,
    ) -> MlxTensorPrimitive {
        let array = mlx_rs::ops::eq(&lhs.array, &rhs.array).expect("Failed to equal");
        MlxTensorPrimitive::new(array)
    }

    fn int_equal_elem(
        lhs: MlxTensorPrimitive,
        rhs: Scalar,
        _out_dtype: BoolDType,
    ) -> MlxTensorPrimitive {
        let rhs: i32 = rhs.elem();
        let scalar = Array::from_int(rhs);
        let array = mlx_rs::ops::eq(&lhs.array, &scalar).expect("Failed to equal_elem");
        MlxTensorPrimitive::new(array)
    }

    fn int_greater(
        lhs: MlxTensorPrimitive,
        rhs: MlxTensorPrimitive,
        _out_dtype: BoolDType,
    ) -> MlxTensorPrimitive {
        let array = mlx_rs::ops::gt(&lhs.array, &rhs.array).expect("Failed to greater");
        MlxTensorPrimitive::new(array)
    }

    fn int_greater_elem(
        lhs: MlxTensorPrimitive,
        rhs: Scalar,
        _out_dtype: BoolDType,
    ) -> MlxTensorPrimitive {
        let rhs: i32 = rhs.elem();
        let scalar = Array::from_int(rhs);
        let array = mlx_rs::ops::gt(&lhs.array, &scalar).expect("Failed to greater_elem");
        MlxTensorPrimitive::new(array)
    }

    fn int_greater_equal(
        lhs: MlxTensorPrimitive,
        rhs: MlxTensorPrimitive,
        _out_dtype: BoolDType,
    ) -> MlxTensorPrimitive {
        let array = mlx_rs::ops::ge(&lhs.array, &rhs.array).expect("Failed to greater_equal");
        MlxTensorPrimitive::new(array)
    }

    fn int_greater_equal_elem(
        lhs: MlxTensorPrimitive,
        rhs: Scalar,
        _out_dtype: BoolDType,
    ) -> MlxTensorPrimitive {
        let rhs: i32 = rhs.elem();
        let scalar = Array::from_int(rhs);
        let array = mlx_rs::ops::ge(&lhs.array, &scalar).expect("Failed to greater_equal_elem");
        MlxTensorPrimitive::new(array)
    }

    fn int_lower(
        lhs: MlxTensorPrimitive,
        rhs: MlxTensorPrimitive,
        _out_dtype: BoolDType,
    ) -> MlxTensorPrimitive {
        let array = mlx_rs::ops::lt(&lhs.array, &rhs.array).expect("Failed to lower");
        MlxTensorPrimitive::new(array)
    }

    fn int_lower_elem(
        lhs: MlxTensorPrimitive,
        rhs: Scalar,
        _out_dtype: BoolDType,
    ) -> MlxTensorPrimitive {
        let rhs: i32 = rhs.elem();
        let scalar = Array::from_int(rhs);
        let array = mlx_rs::ops::lt(&lhs.array, &scalar).expect("Failed to lower_elem");
        MlxTensorPrimitive::new(array)
    }

    fn int_lower_equal(
        lhs: MlxTensorPrimitive,
        rhs: MlxTensorPrimitive,
        _out_dtype: BoolDType,
    ) -> MlxTensorPrimitive {
        let array = mlx_rs::ops::le(&lhs.array, &rhs.array).expect("Failed to lower_equal");
        MlxTensorPrimitive::new(array)
    }

    fn int_lower_equal_elem(
        lhs: MlxTensorPrimitive,
        rhs: Scalar,
        _out_dtype: BoolDType,
    ) -> MlxTensorPrimitive {
        let rhs: i32 = rhs.elem();
        let scalar = Array::from_int(rhs);
        let array = mlx_rs::ops::le(&lhs.array, &scalar).expect("Failed to lower_equal_elem");
        MlxTensorPrimitive::new(array)
    }

    fn int_sum(tensor: MlxTensorPrimitive) -> MlxTensorPrimitive {
        // Global reduction: MLX returns 0-D scalar; burn expects shape [1]
        let array = mlx_rs::ops::sum(&tensor.array, false)
            .expect("Failed to sum")
            .reshape(&[1])
            .expect("reshape to [1]");
        MlxTensorPrimitive::new(array)
    }

    fn int_sum_dim(tensor: MlxTensorPrimitive, dim: usize) -> MlxTensorPrimitive {
        let array =
            mlx_rs::ops::sum_axis(&tensor.array, dim as i32, true).expect("Failed to sum_dim");
        MlxTensorPrimitive::new(array)
    }

    fn int_prod(tensor: MlxTensorPrimitive) -> MlxTensorPrimitive {
        // Global reduction: reshape 0-D result to [1]
        let array = mlx_rs::ops::prod(&tensor.array, false)
            .expect("Failed to prod")
            .reshape(&[1])
            .expect("reshape to [1]");
        MlxTensorPrimitive::new(array)
    }

    fn int_prod_dim(tensor: MlxTensorPrimitive, dim: usize) -> MlxTensorPrimitive {
        let array =
            mlx_rs::ops::prod_axis(&tensor.array, dim as i32, true).expect("Failed to prod_dim");
        MlxTensorPrimitive::new(array)
    }

    fn int_mean_dim(tensor: MlxTensorPrimitive, dim: usize) -> MlxTensorPrimitive {
        // MLX mean returns float; cast back to i32 for integer tensors
        let array = mlx_rs::ops::mean_axis(&tensor.array, dim as i32, true)
            .expect("Failed to mean_dim")
            .as_type::<i32>()
            .expect("cast mean_dim to i32");
        MlxTensorPrimitive::new(array)
    }

    fn int_argmax(tensor: MlxTensorPrimitive, dim: usize) -> MlxTensorPrimitive {
        // MLX argmax returns Uint32; burn expects Int32
        let array = argmax_axis(&tensor.array, dim as i32, true)
            .expect("Failed to argmax")
            .as_type::<i32>()
            .expect("cast argmax to i32");
        MlxTensorPrimitive::new(array)
    }

    fn int_argmin(tensor: MlxTensorPrimitive, dim: usize) -> MlxTensorPrimitive {
        // MLX argmin returns Uint32; burn expects Int32
        let array = argmin_axis(&tensor.array, dim as i32, true)
            .expect("Failed to argmin")
            .as_type::<i32>()
            .expect("cast argmin to i32");
        MlxTensorPrimitive::new(array)
    }

    fn int_max(tensor: MlxTensorPrimitive) -> MlxTensorPrimitive {
        // Global reduction: reshape 0-D result to [1]
        let array = mlx_rs::ops::max(&tensor.array, false)
            .expect("Failed to max")
            .reshape(&[1])
            .expect("reshape to [1]");
        MlxTensorPrimitive::new(array)
    }

    fn int_max_dim(tensor: MlxTensorPrimitive, dim: usize) -> MlxTensorPrimitive {
        let array =
            mlx_rs::ops::max_axis(&tensor.array, dim as i32, true).expect("Failed to max_dim");
        MlxTensorPrimitive::new(array)
    }

    fn int_max_dim_with_indices(
        tensor: MlxTensorPrimitive,
        dim: usize,
    ) -> (MlxTensorPrimitive, MlxTensorPrimitive) {
        let values =
            mlx_rs::ops::max_axis(&tensor.array, dim as i32, true).expect("Failed to max_dim");
        // MLX argmax returns Uint32; burn expects Int32
        let indices = argmax_axis(&tensor.array, dim as i32, true)
            .expect("Failed to argmax")
            .as_type::<i32>()
            .expect("cast argmax to i32");
        (
            MlxTensorPrimitive::new(values),
            MlxTensorPrimitive::new(indices),
        )
    }

    fn int_min(tensor: MlxTensorPrimitive) -> MlxTensorPrimitive {
        // Global reduction: reshape 0-D result to [1]
        let array = mlx_rs::ops::min(&tensor.array, false)
            .expect("Failed to min")
            .reshape(&[1])
            .expect("reshape to [1]");
        MlxTensorPrimitive::new(array)
    }

    fn int_min_dim(tensor: MlxTensorPrimitive, dim: usize) -> MlxTensorPrimitive {
        let array =
            mlx_rs::ops::min_axis(&tensor.array, dim as i32, true).expect("Failed to min_dim");
        MlxTensorPrimitive::new(array)
    }

    fn int_min_dim_with_indices(
        tensor: MlxTensorPrimitive,
        dim: usize,
    ) -> (MlxTensorPrimitive, MlxTensorPrimitive) {
        let values =
            mlx_rs::ops::min_axis(&tensor.array, dim as i32, true).expect("Failed to min_dim");
        // MLX argmin returns Uint32; burn expects Int32
        let indices = argmin_axis(&tensor.array, dim as i32, true)
            .expect("Failed to argmin")
            .as_type::<i32>()
            .expect("cast argmin to i32");
        (
            MlxTensorPrimitive::new(values),
            MlxTensorPrimitive::new(indices),
        )
    }

    fn int_into_float(tensor: MlxTensorPrimitive, _out_dtype: FloatDType) -> MlxTensorPrimitive {
        let array = F::cast_array(&tensor.array);
        MlxTensorPrimitive::new(array)
    }

    fn int_expand(tensor: MlxTensorPrimitive, shape: Shape) -> MlxTensorPrimitive {
        let target_shape: Vec<i32> = shape.iter().map(|&s| s as i32).collect();
        let ndim_target = target_shape.len();
        let ndim_tensor = tensor.array.ndim();
        let src = if ndim_tensor < ndim_target {
            let mut padded = vec![1i32; ndim_target - ndim_tensor];
            padded.extend(tensor.array.shape().iter().map(|&s| s as i32));
            tensor.array.reshape(&padded).expect("pad dims for expand")
        } else {
            tensor.array
        };
        let array = mlx_rs::ops::broadcast_to(&src, &target_shape).expect("Failed to expand");
        MlxTensorPrimitive::new(array)
    }

    fn int_sign(tensor: MlxTensorPrimitive) -> MlxTensorPrimitive {
        let array = mlx_rs::ops::sign(&tensor.array).expect("Failed to sign");
        MlxTensorPrimitive::new(array)
    }

    fn int_sort(tensor: MlxTensorPrimitive, dim: usize, descending: bool) -> MlxTensorPrimitive {
        let sorted = mlx_rs::ops::sort_axis(&tensor.array, dim as i32).expect("Failed to sort");
        if descending {
            let flipped = crate::mlx_shims::flip(&sorted, &[dim as i32]).expect("flip");
            MlxTensorPrimitive::new(flipped)
        } else {
            MlxTensorPrimitive::new(sorted)
        }
    }

    fn int_sort_with_indices(
        tensor: MlxTensorPrimitive,
        dim: usize,
        descending: bool,
    ) -> (MlxTensorPrimitive, MlxTensorPrimitive) {
        let sorted = mlx_rs::ops::sort_axis(&tensor.array, dim as i32).expect("Failed to sort");
        // MLX argsort returns Uint32; burn expects Int32
        let indices = mlx_rs::ops::argsort_axis(&tensor.array, dim as i32)
            .expect("Failed to argsort")
            .as_type::<i32>()
            .expect("cast argsort to i32");
        if descending {
            let sorted = crate::mlx_shims::flip(&sorted, &[dim as i32]).expect("flip sorted");
            let indices = crate::mlx_shims::flip(&indices, &[dim as i32]).expect("flip indices");
            (MlxTensorPrimitive::new(sorted), MlxTensorPrimitive::new(indices))
        } else {
            (MlxTensorPrimitive::new(sorted), MlxTensorPrimitive::new(indices))
        }
    }

    fn int_argsort(
        tensor: MlxTensorPrimitive,
        dim: usize,
        descending: bool,
    ) -> MlxTensorPrimitive {
        // MLX argsort returns Uint32; burn expects Int32
        let indices = mlx_rs::ops::argsort_axis(&tensor.array, dim as i32)
            .expect("Failed to argsort")
            .as_type::<i32>()
            .expect("cast argsort to i32");
        if descending {
            let flipped = crate::mlx_shims::flip(&indices, &[dim as i32]).expect("flip");
            MlxTensorPrimitive::new(flipped)
        } else {
            MlxTensorPrimitive::new(indices)
        }
    }

    fn int_any(tensor: MlxTensorPrimitive, _out_dtype: BoolDType) -> MlxTensorPrimitive {
        // Global reduction: reshape 0-D result to [1]
        let array = mlx_rs::ops::any(&tensor.array, false)
            .expect("Failed to any")
            .reshape(&[1])
            .expect("reshape to [1]");
        MlxTensorPrimitive::new(array)
    }

    fn int_any_dim(
        tensor: MlxTensorPrimitive,
        dim: usize,
        _out_dtype: BoolDType,
    ) -> MlxTensorPrimitive {
        let array =
            mlx_rs::ops::any_axis(&tensor.array, dim as i32, true).expect("Failed to any_dim");
        MlxTensorPrimitive::new(array)
    }

    fn int_all(tensor: MlxTensorPrimitive, _out_dtype: BoolDType) -> MlxTensorPrimitive {
        // Global reduction: reshape 0-D result to [1]
        let array = mlx_rs::ops::all(&tensor.array, false)
            .expect("Failed to all")
            .reshape(&[1])
            .expect("reshape to [1]");
        MlxTensorPrimitive::new(array)
    }

    fn int_all_dim(
        tensor: MlxTensorPrimitive,
        dim: usize,
        _out_dtype: BoolDType,
    ) -> MlxTensorPrimitive {
        let array =
            mlx_rs::ops::all_axis(&tensor.array, dim as i32, true).expect("Failed to all_dim");
        MlxTensorPrimitive::new(array)
    }

    fn int_matmul(lhs: MlxTensorPrimitive, rhs: MlxTensorPrimitive) -> MlxTensorPrimitive {
        // MLX matmul requires float, so cast to backend float type, matmul, then cast back
        let lhs_f = F::cast_array(&lhs.array);
        let rhs_f = F::cast_array(&rhs.array);
        let result = lhs_f.matmul(&rhs_f).expect("matmul");
        let array = result.as_type::<i32>().expect("cast back");
        MlxTensorPrimitive::new(array)
    }

    fn int_cast(tensor: MlxTensorPrimitive, dtype: IntDType) -> MlxTensorPrimitive {
        let array = match dtype {
            IntDType::I32 => tensor.array.as_type::<i32>().expect("cast to i32"),
            IntDType::I64 => tensor.array.as_type::<i64>().expect("cast to i64"),
            IntDType::I16 => tensor.array.as_type::<i16>().expect("cast to i16"),
            IntDType::I8 => tensor.array.as_type::<i8>().expect("cast to i8"),
            _ => tensor.array,
        };
        MlxTensorPrimitive::new(array)
    }

    fn int_cumsum(tensor: MlxTensorPrimitive, dim: usize) -> MlxTensorPrimitive {
        let array =
            mlx_rs::ops::cumsum(&tensor.array, dim as i32, None, None).expect("Failed to cumsum");
        MlxTensorPrimitive::new(array)
    }

    fn int_cumprod(tensor: MlxTensorPrimitive, dim: usize) -> MlxTensorPrimitive {
        let array =
            mlx_rs::ops::cumprod(&tensor.array, dim as i32, None, None).expect("Failed to cumprod");
        MlxTensorPrimitive::new(array)
    }

    fn int_cummin(tensor: MlxTensorPrimitive, dim: usize) -> MlxTensorPrimitive {
        let array =
            mlx_rs::ops::cummin(&tensor.array, dim as i32, None, None).expect("Failed to cummin");
        MlxTensorPrimitive::new(array)
    }

    fn int_cummax(tensor: MlxTensorPrimitive, dim: usize) -> MlxTensorPrimitive {
        let array =
            mlx_rs::ops::cummax(&tensor.array, dim as i32, None, None).expect("Failed to cummax");
        MlxTensorPrimitive::new(array)
    }

    fn int_unfold(
        tensor: MlxTensorPrimitive,
        dim: usize,
        size: usize,
        step: usize,
    ) -> MlxTensorPrimitive {
        let shape = tensor.shape().to_vec();
        let dim_size = shape[dim];
        let num_windows = (dim_size - size) / step + 1;

        let mut window_indices = Vec::new();
        for w in 0..num_windows {
            let start = w * step;
            for i in 0..size {
                window_indices.push((start + i) as i32);
            }
        }

        let indices = Array::from_slice(&window_indices, &[(num_windows * size) as i32]);
        let gathered = take_axis(&tensor.array, &indices, dim as i32).expect("take");

        let mut mid_shape: Vec<i32> = shape.iter().map(|&s| s as i32).collect();
        mid_shape[dim] = num_windows as i32;
        mid_shape.insert(dim + 1, size as i32);
        let mid = gathered.reshape(&mid_shape).expect("reshape mid");

        let ndim = mid_shape.len();
        let mut perm: Vec<i32> = (0..ndim as i32).collect();
        perm.remove(dim + 1);
        perm.push((dim + 1) as i32);
        let array = mlx_rs::ops::transpose_axes(&mid, &perm).expect("transpose unfold");

        MlxTensorPrimitive::new(array)
    }

    // Bitwise operations - implemented in software as mlx-rs doesn't expose bitwise ops
    fn bitwise_and(lhs: MlxTensorPrimitive, rhs: MlxTensorPrimitive) -> MlxTensorPrimitive {
        lhs.array.eval().expect("eval");
        rhs.array.eval().expect("eval");
        let lhs_data: Vec<i32> = lhs.array.as_slice().to_vec();
        let rhs_data: Vec<i32> = rhs.array.as_slice().to_vec();
        let result: Vec<i32> = lhs_data
            .iter()
            .zip(rhs_data.iter())
            .map(|(a, b)| a & b)
            .collect();
        let shape: Vec<i32> = lhs.shape().iter().map(|&s| s as i32).collect();
        MlxTensorPrimitive::new(Array::from_slice(&result, &shape))
    }

    fn bitwise_and_scalar(lhs: MlxTensorPrimitive, rhs: Scalar) -> MlxTensorPrimitive {
        let rhs: i32 = rhs.elem();
        lhs.array.eval().expect("eval");
        let lhs_data: Vec<i32> = lhs.array.as_slice().to_vec();
        let result: Vec<i32> = lhs_data.iter().map(|a| a & rhs).collect();
        let shape: Vec<i32> = lhs.shape().iter().map(|&s| s as i32).collect();
        MlxTensorPrimitive::new(Array::from_slice(&result, &shape))
    }

    fn bitwise_or(lhs: MlxTensorPrimitive, rhs: MlxTensorPrimitive) -> MlxTensorPrimitive {
        lhs.array.eval().expect("eval");
        rhs.array.eval().expect("eval");
        let lhs_data: Vec<i32> = lhs.array.as_slice().to_vec();
        let rhs_data: Vec<i32> = rhs.array.as_slice().to_vec();
        let result: Vec<i32> = lhs_data
            .iter()
            .zip(rhs_data.iter())
            .map(|(a, b)| a | b)
            .collect();
        let shape: Vec<i32> = lhs.shape().iter().map(|&s| s as i32).collect();
        MlxTensorPrimitive::new(Array::from_slice(&result, &shape))
    }

    fn bitwise_or_scalar(lhs: MlxTensorPrimitive, rhs: Scalar) -> MlxTensorPrimitive {
        let rhs: i32 = rhs.elem();
        lhs.array.eval().expect("eval");
        let lhs_data: Vec<i32> = lhs.array.as_slice().to_vec();
        let result: Vec<i32> = lhs_data.iter().map(|a| a | rhs).collect();
        let shape: Vec<i32> = lhs.shape().iter().map(|&s| s as i32).collect();
        MlxTensorPrimitive::new(Array::from_slice(&result, &shape))
    }

    fn bitwise_xor(lhs: MlxTensorPrimitive, rhs: MlxTensorPrimitive) -> MlxTensorPrimitive {
        lhs.array.eval().expect("eval");
        rhs.array.eval().expect("eval");
        let lhs_data: Vec<i32> = lhs.array.as_slice().to_vec();
        let rhs_data: Vec<i32> = rhs.array.as_slice().to_vec();
        let result: Vec<i32> = lhs_data
            .iter()
            .zip(rhs_data.iter())
            .map(|(a, b)| a ^ b)
            .collect();
        let shape: Vec<i32> = lhs.shape().iter().map(|&s| s as i32).collect();
        MlxTensorPrimitive::new(Array::from_slice(&result, &shape))
    }

    fn bitwise_xor_scalar(lhs: MlxTensorPrimitive, rhs: Scalar) -> MlxTensorPrimitive {
        let rhs: i32 = rhs.elem();
        lhs.array.eval().expect("eval");
        let lhs_data: Vec<i32> = lhs.array.as_slice().to_vec();
        let result: Vec<i32> = lhs_data.iter().map(|a| a ^ rhs).collect();
        let shape: Vec<i32> = lhs.shape().iter().map(|&s| s as i32).collect();
        MlxTensorPrimitive::new(Array::from_slice(&result, &shape))
    }

    fn bitwise_not(tensor: MlxTensorPrimitive) -> MlxTensorPrimitive {
        tensor.array.eval().expect("eval");
        let data: Vec<i32> = tensor.array.as_slice().to_vec();
        let result: Vec<i32> = data.iter().map(|a| !a).collect();
        let shape: Vec<i32> = tensor.shape().iter().map(|&s| s as i32).collect();
        MlxTensorPrimitive::new(Array::from_slice(&result, &shape))
    }

    fn bitwise_left_shift(lhs: MlxTensorPrimitive, rhs: MlxTensorPrimitive) -> MlxTensorPrimitive {
        lhs.array.eval().expect("eval");
        rhs.array.eval().expect("eval");
        let lhs_data: Vec<i32> = lhs.array.as_slice().to_vec();
        let rhs_data: Vec<i32> = rhs.array.as_slice().to_vec();
        let result: Vec<i32> = lhs_data
            .iter()
            .zip(rhs_data.iter())
            .map(|(a, b)| a << b)
            .collect();
        let shape: Vec<i32> = lhs.shape().iter().map(|&s| s as i32).collect();
        MlxTensorPrimitive::new(Array::from_slice(&result, &shape))
    }

    fn bitwise_left_shift_scalar(lhs: MlxTensorPrimitive, rhs: Scalar) -> MlxTensorPrimitive {
        let rhs: i32 = rhs.elem();
        lhs.array.eval().expect("eval");
        let lhs_data: Vec<i32> = lhs.array.as_slice().to_vec();
        let result: Vec<i32> = lhs_data.iter().map(|a| a << rhs).collect();
        let shape: Vec<i32> = lhs.shape().iter().map(|&s| s as i32).collect();
        MlxTensorPrimitive::new(Array::from_slice(&result, &shape))
    }

    fn bitwise_right_shift(lhs: MlxTensorPrimitive, rhs: MlxTensorPrimitive) -> MlxTensorPrimitive {
        lhs.array.eval().expect("eval");
        rhs.array.eval().expect("eval");
        let lhs_data: Vec<i32> = lhs.array.as_slice().to_vec();
        let rhs_data: Vec<i32> = rhs.array.as_slice().to_vec();
        let result: Vec<i32> = lhs_data
            .iter()
            .zip(rhs_data.iter())
            .map(|(a, b)| a >> b)
            .collect();
        let shape: Vec<i32> = lhs.shape().iter().map(|&s| s as i32).collect();
        MlxTensorPrimitive::new(Array::from_slice(&result, &shape))
    }

    fn bitwise_right_shift_scalar(lhs: MlxTensorPrimitive, rhs: Scalar) -> MlxTensorPrimitive {
        let rhs: i32 = rhs.elem();
        lhs.array.eval().expect("eval");
        let lhs_data: Vec<i32> = lhs.array.as_slice().to_vec();
        let result: Vec<i32> = lhs_data.iter().map(|a| a >> rhs).collect();
        let shape: Vec<i32> = lhs.shape().iter().map(|&s| s as i32).collect();
        MlxTensorPrimitive::new(Array::from_slice(&result, &shape))
    }
}
