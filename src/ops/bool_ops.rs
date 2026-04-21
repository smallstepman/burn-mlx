//! Boolean tensor operations for MLX backend.

use burn_tensor::{
    backend::ExecutionError, ops::BoolTensorOps, BoolDType, FloatDType, IntDType, Scalar, Shape,
    Slice, TensorData,
};
use mlx_rs::ops::indexing::{take_along_axis, take_axis};
use mlx_rs::Array;

use crate::backend::{Mlx, MlxTensorPrimitive};
use crate::device::MlxDevice;
use crate::element::FloatMlxElement;

impl<F: FloatMlxElement> BoolTensorOps<Self> for Mlx<F> {
    fn bool_from_data(data: TensorData, device: &MlxDevice) -> MlxTensorPrimitive {
        let mlx_device = device.to_mlx_device();
        mlx_rs::Device::set_default(&mlx_device);

        let shape: Vec<i32> = data.shape.iter().map(|&s| s as i32).collect();
        let values: Vec<bool> = data.to_vec().expect("Failed to convert data to bool vec");
        let array = Array::from_slice(&values, &shape);

        MlxTensorPrimitive::new(array)
    }

    async fn bool_into_data(tensor: MlxTensorPrimitive) -> Result<TensorData, ExecutionError> {
        let shape = tensor.shape().to_vec();
        let contiguous = crate::mlx_shims::contiguous(&tensor.array).expect("Failed to make contiguous");
        contiguous.eval().expect("Failed to evaluate tensor");
        let data: Vec<bool> = contiguous.as_slice().to_vec();
        Ok(TensorData::new(data, shape))
    }

    fn bool_device(_tensor: &MlxTensorPrimitive) -> MlxDevice {
        MlxDevice::Gpu
    }

    fn bool_to_device(tensor: MlxTensorPrimitive, _device: &MlxDevice) -> MlxTensorPrimitive {
        tensor
    }

    fn bool_empty(shape: Shape, device: &MlxDevice, _dtype: BoolDType) -> MlxTensorPrimitive {
        let mlx_device = device.to_mlx_device();
        mlx_rs::Device::set_default(&mlx_device);

        let shape_i32: Vec<i32> = shape.iter().map(|&s| s as i32).collect();
        let array = Array::zeros::<bool>(&shape_i32).expect("Failed to create empty bool array");

        MlxTensorPrimitive::new(array)
    }

    fn bool_zeros(shape: Shape, device: &MlxDevice, _dtype: BoolDType) -> MlxTensorPrimitive {
        Self::bool_empty(shape, device, _dtype)
    }

    fn bool_ones(shape: Shape, device: &MlxDevice, _dtype: BoolDType) -> MlxTensorPrimitive {
        let mlx_device = device.to_mlx_device();
        mlx_rs::Device::set_default(&mlx_device);

        let shape_i32: Vec<i32> = shape.iter().map(|&s| s as i32).collect();
        let array = Array::ones::<bool>(&shape_i32).expect("Failed to create ones bool array");

        MlxTensorPrimitive::new(array)
    }

    fn bool_reshape(tensor: MlxTensorPrimitive, shape: Shape) -> MlxTensorPrimitive {
        let shape_i32: Vec<i32> = shape.iter().map(|&s| s as i32).collect();
        let array = tensor.array.reshape(&shape_i32).expect("Failed to reshape");
        MlxTensorPrimitive::new(array)
    }

    fn bool_slice(tensor: MlxTensorPrimitive, slices: &[Slice]) -> MlxTensorPrimitive {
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
        let array =
            crate::mlx_shims::slice(&tensor.array, &starts, &stops, None).expect("Failed to slice");
        MlxTensorPrimitive::new(array)
    }

    fn bool_slice_assign(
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
        let array = crate::mlx_shims::slice_update(&tensor.array, &value.array, &starts, &stops, None)
            .expect("Failed to slice_assign");
        MlxTensorPrimitive::new(array)
    }

    fn bool_into_int(tensor: MlxTensorPrimitive, _out_dtype: IntDType) -> MlxTensorPrimitive {
        let array = tensor
            .array
            .as_type::<i32>()
            .expect("Failed to cast to int");
        MlxTensorPrimitive::new(array)
    }

    fn bool_into_float(tensor: MlxTensorPrimitive, _out_dtype: FloatDType) -> MlxTensorPrimitive {
        let array = F::cast_array(&tensor.array);
        MlxTensorPrimitive::new(array)
    }

    fn bool_not(tensor: MlxTensorPrimitive) -> MlxTensorPrimitive {
        let array = mlx_rs::ops::logical_not(&tensor.array).expect("Failed to logical_not");
        MlxTensorPrimitive::new(array)
    }

    fn bool_and(lhs: MlxTensorPrimitive, rhs: MlxTensorPrimitive) -> MlxTensorPrimitive {
        let array =
            mlx_rs::ops::logical_and(&lhs.array, &rhs.array).expect("Failed to logical_and");
        MlxTensorPrimitive::new(array)
    }

    fn bool_or(lhs: MlxTensorPrimitive, rhs: MlxTensorPrimitive) -> MlxTensorPrimitive {
        let array = mlx_rs::ops::logical_or(&lhs.array, &rhs.array).expect("Failed to logical_or");
        MlxTensorPrimitive::new(array)
    }

    fn bool_swap_dims(tensor: MlxTensorPrimitive, dim1: usize, dim2: usize) -> MlxTensorPrimitive {
        let ndim = tensor.shape().len();
        let mut axes: Vec<i32> = (0..ndim as i32).collect();
        axes.swap(dim1, dim2);
        let array = mlx_rs::ops::transpose_axes(&tensor.array, &axes).expect("Failed to swap dims");
        MlxTensorPrimitive::new(array)
    }

    fn bool_permute(tensor: MlxTensorPrimitive, axes: &[usize]) -> MlxTensorPrimitive {
        let axes_i32: Vec<i32> = axes.iter().map(|&a| a as i32).collect();
        let array =
            mlx_rs::ops::transpose_axes(&tensor.array, &axes_i32).expect("Failed to permute");
        MlxTensorPrimitive::new(array)
    }

    fn bool_flip(tensor: MlxTensorPrimitive, axes: &[usize]) -> MlxTensorPrimitive {
        let axes_i32: Vec<i32> = axes.iter().map(|&a| a as i32).collect();
        let array = crate::mlx_shims::flip(&tensor.array, &axes_i32[..]).expect("Failed to flip");
        MlxTensorPrimitive::new(array)
    }

    fn bool_expand(tensor: MlxTensorPrimitive, shape: Shape) -> MlxTensorPrimitive {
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

    fn bool_equal(lhs: MlxTensorPrimitive, rhs: MlxTensorPrimitive) -> MlxTensorPrimitive {
        let array = mlx_rs::ops::eq(&lhs.array, &rhs.array).expect("Failed to equal");
        MlxTensorPrimitive::new(array)
    }

    fn bool_equal_elem(lhs: MlxTensorPrimitive, rhs: Scalar) -> MlxTensorPrimitive {
        let val: bool = rhs.elem();
        let scalar = Array::from_slice(&[val], &[1]);
        let array = mlx_rs::ops::eq(&lhs.array, &scalar).expect("Failed to equal_elem");
        MlxTensorPrimitive::new(array)
    }

    fn bool_any(tensor: MlxTensorPrimitive) -> MlxTensorPrimitive {
        // Global reduction: reshape 0-D result to [1]
        let array = mlx_rs::ops::any(&tensor.array, false)
            .expect("Failed to any")
            .reshape(&[1])
            .expect("reshape to [1]");
        MlxTensorPrimitive::new(array)
    }

    fn bool_any_dim(tensor: MlxTensorPrimitive, dim: usize) -> MlxTensorPrimitive {
        let array =
            mlx_rs::ops::any_axis(&tensor.array, dim as i32, true).expect("Failed to any_dim");
        MlxTensorPrimitive::new(array)
    }

    fn bool_all(tensor: MlxTensorPrimitive) -> MlxTensorPrimitive {
        // Global reduction: reshape 0-D result to [1]
        let array = mlx_rs::ops::all(&tensor.array, false)
            .expect("Failed to all")
            .reshape(&[1])
            .expect("reshape to [1]");
        MlxTensorPrimitive::new(array)
    }

    fn bool_all_dim(tensor: MlxTensorPrimitive, dim: usize) -> MlxTensorPrimitive {
        let array =
            mlx_rs::ops::all_axis(&tensor.array, dim as i32, true).expect("Failed to all_dim");
        MlxTensorPrimitive::new(array)
    }

    fn bool_mask_where(
        tensor: MlxTensorPrimitive,
        mask: MlxTensorPrimitive,
        value: MlxTensorPrimitive,
    ) -> MlxTensorPrimitive {
        let array = mlx_rs::ops::r#where(&mask.array, &value.array, &tensor.array)
            .expect("Failed to mask_where");
        MlxTensorPrimitive::new(array)
    }

    fn bool_mask_fill(
        tensor: MlxTensorPrimitive,
        mask: MlxTensorPrimitive,
        value: Scalar,
    ) -> MlxTensorPrimitive {
        let val: bool = value.elem();
        let fill_val = Array::from_slice(&[val], &[1]);
        let fill_broadcast = mlx_rs::ops::broadcast_to(&fill_val, tensor.array.shape())
            .expect("Failed to broadcast");
        let array = mlx_rs::ops::r#where(&mask.array, &fill_broadcast, &tensor.array)
            .expect("Failed to mask_fill");
        MlxTensorPrimitive::new(array)
    }

    fn bool_gather(
        dim: usize,
        tensor: MlxTensorPrimitive,
        indices: MlxTensorPrimitive,
    ) -> MlxTensorPrimitive {
        let array =
            take_along_axis(&tensor.array, &indices.array, dim as i32).expect("Failed to gather");
        MlxTensorPrimitive::new(array)
    }

    fn bool_scatter_or(
        dim: usize,
        tensor: MlxTensorPrimitive,
        indices: MlxTensorPrimitive,
        value: MlxTensorPrimitive,
    ) -> MlxTensorPrimitive {
        // OR semantics: cast bool→i32, GPU scatter-add, cast non-zero→bool.
        // MLX scatter requires arithmetic types; stay on GPU throughout.
        let tensor_i32 = tensor.array.as_type::<i32>().expect("bool tensor to i32");
        let value_i32 = value.array.as_type::<i32>().expect("bool value to i32");

        let scattered = if indices.array.ndim() == 1 {
            crate::mlx_shims::nd_select_add(&tensor_i32, dim, &indices.array, &value_i32)
                .expect("bool_scatter_or: nd_select_add")
        } else {
            crate::mlx_shims::nd_scatter_add(&tensor_i32, dim, &indices.array, &value_i32)
                .expect("bool_scatter_or: nd_scatter_add")
        };
        let array = scattered.as_type::<bool>().expect("i32 to bool");
        MlxTensorPrimitive::new(array)
    }

    async fn bool_argwhere(tensor: MlxTensorPrimitive, _out_dtype: IntDType) -> MlxTensorPrimitive {
        let shape = tensor.shape().to_vec();
        let ndim = shape.len();
        let size = tensor.array.size();
        // Force contiguous i32 copy, then read flat data in C-order
        let as_int = tensor.array.as_type::<i32>().expect("bool to i32");
        let cont = crate::mlx_shims::contiguous(&as_int).expect("contiguous");
        cont.eval().expect("eval");
        let flat_data: Vec<i32> = cont.reshape(&[size as i32]).expect("reshape").as_slice().to_vec();
        let mut result: Vec<i32> = Vec::new();
        let mut count = 0usize;
        for (flat_idx, &val) in flat_data.iter().enumerate() {
            if val != 0 {
                let mut remaining = flat_idx;
                let mut indices = vec![0i32; ndim];
                for d in (0..ndim).rev() {
                    indices[d] = (remaining % shape[d]) as i32;
                    remaining /= shape[d];
                }
                result.extend_from_slice(&indices);
                count += 1;
            }
        }
        if count == 0 {
            let empty = Array::zeros::<i32>(&[0, ndim as i32]).expect("zeros");
            return MlxTensorPrimitive::new(empty);
        }
        let array = Array::from_slice(&result, &[count as i32, ndim as i32]);
        MlxTensorPrimitive::new(array)
    }

    fn bool_repeat_dim(tensor: MlxTensorPrimitive, dim: usize, times: usize) -> MlxTensorPrimitive {
        // burn's repeat_dim has tile semantics (full-axis repetition), not numpy.repeat
        // Use mlx_rs::ops::tile with reps=[1,...,times,...,1] to tile along `dim`
        let ndim = tensor.array.ndim();
        let mut reps = vec![1i32; ndim];
        reps[dim] = times as i32;
        let array = mlx_rs::ops::tile(&tensor.array, &reps).expect("Failed to tile (repeat)");
        MlxTensorPrimitive::new(array)
    }

    fn bool_select(
        tensor: MlxTensorPrimitive,
        dim: usize,
        indices: MlxTensorPrimitive,
    ) -> MlxTensorPrimitive {
        let array =
            take_axis(&tensor.array, &indices.array, dim as i32).expect("Failed to bool_select");
        MlxTensorPrimitive::new(array)
    }

    fn bool_select_or(
        tensor: MlxTensorPrimitive,
        dim: usize,
        indices: MlxTensorPrimitive,
        value: MlxTensorPrimitive,
    ) -> MlxTensorPrimitive {
        // OR semantics: cast bool→i32, GPU-native select-add, cast non-zero→bool.
        let tensor_i32 = tensor.array.as_type::<i32>().expect("bool tensor to i32");
        let value_i32 = value.array.as_type::<i32>().expect("bool value to i32");
        let scattered = crate::mlx_shims::nd_select_add(
            &tensor_i32,
            dim,
            &indices.array,
            &value_i32,
        )
        .expect("bool_select_or: nd_select_add");
        let array = scattered.as_type::<bool>().expect("i32 to bool");
        MlxTensorPrimitive::new(array)
    }

    fn bool_unfold(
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
}
