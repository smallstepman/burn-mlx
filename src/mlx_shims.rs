//! Shim functions for MLX operations not exposed by upstream mlx-rs.
//!
//! These wrap raw mlx_sys C bindings for slice, slice_update, flip, scatter_add,
//! and contiguous (force a contiguous in-memory copy).

use mlx_rs::{Array, Stream, error::Exception};

/// Force a contiguous (C-order) copy of the array in GPU memory.
/// Required before reading `as_slice()` on arrays produced by take_axis,
/// transpose, or any other op that may leave non-contiguous strides.
pub fn contiguous(a: &Array) -> Result<Array, Exception> {
    let stream = Stream::default();
    unsafe {
        let mut res = mlx_sys::mlx_array_new();
        let status = mlx_sys::mlx_contiguous(&mut res, a.as_ptr(), false, stream.as_ptr());
        if status != 0 {
            mlx_sys::mlx_array_free(res);
            return Err(Exception::custom("mlx_contiguous failed"));
        }
        Ok(Array::from_ptr(res))
    }
}

/// Slice a tensor along multiple axes.
/// Handles negative strides by decomposing into flip + forward-slice.
pub fn slice(
    a: &Array,
    start: &[i32],
    stop: &[i32],
    strides: Option<&[i32]>,
) -> Result<Array, Exception> {
    let stream = Stream::default();
    let ndim = start.len();
    let default_strides: Vec<i32> = vec![1; ndim];
    let strides_ref = strides.unwrap_or(&default_strides);

    // If any stride is negative, decompose into flip + forward slice
    if strides_ref.iter().any(|&s| s < 0) {
        // Axes with negative strides need flipping
        let flip_axes: Vec<i32> = strides_ref
            .iter()
            .enumerate()
            .filter(|(_, &s)| s < 0)
            .map(|(i, _)| i as i32)
            .collect();

        // Flip along all negative-stride axes
        let flipped = flip(a, &flip_axes)?;

        // Compute new start/stop/strides in the flipped coordinate system
        let arr_shape = a.shape();
        let mut new_start = start.to_vec();
        let mut new_stop = stop.to_vec();
        let mut new_strides: Vec<i32> = strides_ref.to_vec();

        for i in 0..ndim {
            if strides_ref[i] < 0 {
                let dim_size = arr_shape[i] as i32;
                let abs_step = strides_ref[i].unsigned_abs() as i32;
                // Map [start..stop] in original to [dim_size-stop..dim_size-start] in flipped
                let orig_start = start[i];
                let orig_stop = stop[i];
                new_start[i] = dim_size - orig_stop;
                new_stop[i] = dim_size - orig_start;
                new_strides[i] = abs_step;
            }
        }
        return slice_device(&flipped, &new_start, &new_stop, Some(&new_strides), &stream);
    }

    slice_device(a, start, stop, strides, &stream)
}

/// Slice a tensor along multiple axes (explicit stream).
pub fn slice_device(
    a: &Array,
    start: &[i32],
    stop: &[i32],
    strides: Option<&[i32]>,
    stream: &Stream,
) -> Result<Array, Exception> {
    let default_strides: Vec<i32> = vec![1; start.len()];
    let strides = strides.unwrap_or(&default_strides);
    unsafe {
        let mut res = mlx_sys::mlx_array_new();
        let status = mlx_sys::mlx_slice(
            &mut res,
            a.as_ptr(),
            start.as_ptr(),
            start.len(),
            stop.as_ptr(),
            stop.len(),
            strides.as_ptr(),
            strides.len(),
            stream.as_ptr(),
        );
        if status != 0 {
            mlx_sys::mlx_array_free(res);
            return Err(Exception::custom("mlx_slice failed"));
        }
        Ok(Array::from_ptr(res))
    }
}

/// Update a slice of a tensor.
/// Handles negative strides by decomposing into flip + forward-update + flip.
pub fn slice_update(
    src: &Array,
    update: &Array,
    start: &[i32],
    stop: &[i32],
    strides: Option<&[i32]>,
) -> Result<Array, Exception> {
    let stream = Stream::default();
    let ndim = start.len();
    let default_strides: Vec<i32> = vec![1; ndim];
    let strides_ref = strides.unwrap_or(&default_strides);

    // If any stride is negative, use flip decomposition
    if strides_ref.iter().any(|&s| s < 0) {
        let flip_axes: Vec<i32> = strides_ref
            .iter()
            .enumerate()
            .filter(|(_, &s)| s < 0)
            .map(|(i, _)| i as i32)
            .collect();

        let flipped_src = flip(src, &flip_axes)?;

        let arr_shape = src.shape();
        let mut new_start = start.to_vec();
        let mut new_stop = stop.to_vec();
        let mut new_strides: Vec<i32> = strides_ref.to_vec();

        for i in 0..ndim {
            if strides_ref[i] < 0 {
                let dim_size = arr_shape[i] as i32;
                let abs_step = strides_ref[i].unsigned_abs() as i32;
                let orig_start = start[i];
                let orig_stop = stop[i];
                new_start[i] = dim_size - orig_stop;
                new_stop[i] = dim_size - orig_start;
                new_strides[i] = abs_step;
            }
        }

        let updated_flipped = slice_update_device(
            &flipped_src, update, &new_start, &new_stop, Some(&new_strides), &stream,
        )?;
        return flip(&updated_flipped, &flip_axes);
    }

    slice_update_device(src, update, start, stop, strides, &stream)
}

/// Update a slice of a tensor (explicit stream).
pub fn slice_update_device(
    src: &Array,
    update: &Array,
    start: &[i32],
    stop: &[i32],
    strides: Option<&[i32]>,
    stream: &Stream,
) -> Result<Array, Exception> {
    let default_strides: Vec<i32> = vec![1; start.len()];
    let strides = strides.unwrap_or(&default_strides);
    unsafe {
        let mut res = mlx_sys::mlx_array_new();
        let status = mlx_sys::mlx_slice_update(
            &mut res,
            src.as_ptr(),
            update.as_ptr(),
            start.as_ptr(),
            start.len(),
            stop.as_ptr(),
            stop.len(),
            strides.as_ptr(),
            strides.len(),
            stream.as_ptr(),
        );
        if status != 0 {
            mlx_sys::mlx_array_free(res);
            return Err(Exception::custom("mlx_slice_update failed"));
        }
        Ok(Array::from_ptr(res))
    }
}

/// Flip (reverse) a tensor along specified axes.
pub fn flip(a: &Array, axes: &[i32]) -> Result<Array, Exception> {
    let ndim = a.ndim() as i32;
    let mut result = a.clone();
    for &ax in axes {
        let ax_norm = if ax < 0 { ax + ndim } else { ax };
        let dim_size = result.shape()[ax_norm as usize] as i32;
        let rev_indices: Vec<i32> = (0..dim_size).rev().collect();
        let idx = mlx_rs::Array::from_slice(&rev_indices, &[dim_size]);
        result = mlx_rs::ops::indexing::take_axis(&result, &idx, ax_norm)
            .map_err(|_| Exception::custom("take_axis failed in flip"))?;
    }
    Ok(result)
}

/// Flip (reverse) a tensor along specified axes (explicit stream, kept for API compat).
pub fn flip_device(a: &Array, axes: &[i32], _stream: &Stream) -> Result<Array, Exception> {
    flip(a, axes)
}

/// Expand 1-D indices `[K]` to an N-D array for `select_add` scatter.
///
/// The result has `target_shape` where position `dim` has size K and all other
/// dims are broadcast (stride-0) copies, giving every position `(i,..,k,..,j)`
/// the value `indices[k]`.  Pass the result directly to `scatter_add_single`.
pub fn expand_indices_for_select(
    indices: &Array,
    target_shape: &[i32],
    dim: usize,
) -> Result<Array, Exception> {
    let ndim = target_shape.len();
    let mut reshape = vec![1i32; ndim];
    reshape[dim] = indices.size() as i32;
    let reshaped = indices
        .reshape(&reshape)
        .map_err(|_| Exception::custom("reshape failed in expand_indices_for_select"))?;
    mlx_rs::ops::broadcast_to(&reshaped, target_shape)
        .map_err(|_| Exception::custom("broadcast_to failed in expand_indices_for_select"))
}

/// Scatter-add with a single axis (replaces the vector form for single-axis scatter).
/// For each position in `updates`: `result[indices[...]] += updates[...]`
/// Indices must have the same shape as `updates`.
pub fn scatter_add_single(
    a: &Array,
    indices: &Array,
    updates: &Array,
    axis: i32,
) -> Result<Array, Exception> {
    unsafe {
        let stream = Stream::default();
        let mut res = mlx_sys::mlx_array_new();
        let status = mlx_sys::mlx_scatter_add_single(
            &mut res,
            a.as_ptr(),
            indices.as_ptr(),
            updates.as_ptr(),
            axis,
            stream.as_ptr(),
        );
        if status != 0 {
            mlx_sys::mlx_array_free(res);
            return Err(Exception::custom("mlx_scatter_add_single failed"));
        }
        Ok(Array::from_ptr(res))
    }
}

/// Scatter-add values into a tensor at specified indices along a single axis.
pub fn scatter_add(
    a: &Array,
    indices: &[&Array],
    updates: &Array,
    axes: &[i32],
) -> Result<Array, Exception> {
    let stream = Stream::default();
    scatter_add_device(a, indices, updates, axes, &stream)
}

/// Scatter-add values into a tensor (explicit stream).
pub fn scatter_add_device(
    a: &Array,
    indices: &[&Array],
    updates: &Array,
    axes: &[i32],
    stream: &Stream,
) -> Result<Array, Exception> {
    unsafe {
        // Build the mlx_vector_array from the index arrays
        let c_indices = mlx_sys::mlx_vector_array_new();
        for idx in indices {
            let status =
                mlx_sys::mlx_vector_array_append_value(c_indices, idx.as_ptr());
            if status != 0 {
                mlx_sys::mlx_vector_array_free(c_indices);
                return Err(Exception::custom("mlx_vector_array_append_value failed"));
            }
        }

        let mut res = mlx_sys::mlx_array_new();
        let status = mlx_sys::mlx_scatter_add(
            &mut res,
            a.as_ptr(),
            c_indices,
            updates.as_ptr(),
            axes.as_ptr(),
            axes.len(),
            stream.as_ptr(),
        );
        mlx_sys::mlx_vector_array_free(c_indices);
        if status != 0 {
            mlx_sys::mlx_array_free(res);
            return Err(Exception::custom("mlx_scatter_add failed"));
        }
        Ok(Array::from_ptr(res))
    }
}

/// GPU-native element-wise scatter-add.
///
/// Semantics: `result[.., indices[p], ..] += values[p]` for each element position p along `dim`.
/// `indices` has the same N-D shape as `values`.
///
/// Implementation: computes flat C-order destination indices, flattens both tensors to 1-D,
/// then calls `scatter_add` (1-axis form).  MLX shape contract: updates = `[M, 1]`.
/// No `as_slice()` call; only shape metadata is read on the CPU side.
pub fn nd_scatter_add(
    a: &Array,
    dim: usize,
    indices: &Array,
    values: &Array,
) -> Result<Array, Exception> {
    let a_shape_raw = a.shape();
    let val_shape_raw = values.shape();
    let ndim = val_shape_raw.len();

    let a_shape: Vec<usize> = a_shape_raw.iter().map(|&s| s as usize).collect();
    let val_shape: Vec<usize> = val_shape_raw.iter().map(|&s| s as usize).collect();
    let mut a_strides = vec![1usize; ndim];
    let mut v_strides = vec![1usize; ndim];
    for i in (0..ndim.saturating_sub(1)).rev() {
        a_strides[i] = a_strides[i + 1] * a_shape[i + 1];
        v_strides[i] = v_strides[i + 1] * val_shape[i + 1];
    }
    let m: usize = val_shape.iter().product();

    // CPU-side: flat offset for non-dim axes.
    let cpu_offsets: Vec<i32> = (0..m)
        .map(|k| {
            let mut off = 0i32;
            for d in 0..ndim {
                if d != dim {
                    let coord = ((k / v_strides[d]) % val_shape[d]) as i32;
                    off += coord * a_strides[d] as i32;
                }
            }
            off
        })
        .collect();
    let cpu_off_arr = Array::from_slice(&cpu_offsets, &[m as i32]);

    // GPU-side: dim-axis flat offset = indices[position] * a_strides[dim].
    let indices_i32 = indices
        .as_type::<i32>()
        .map_err(|_| Exception::custom("nd_scatter_add: cast indices to i32"))?;
    let indices_flat = indices_i32
        .reshape(&[m as i32])
        .map_err(|_| Exception::custom("nd_scatter_add: reshape indices"))?;
    let stride_scalar = Array::from_slice(&[a_strides[dim] as i32], &[1]);
    let dim_part = mlx_rs::ops::multiply(&indices_flat, &stride_scalar)
        .map_err(|_| Exception::custom("nd_scatter_add: multiply stride"))?;
    let flat_idx = mlx_rs::ops::add(&cpu_off_arr, &dim_part)
        .map_err(|_| Exception::custom("nd_scatter_add: add offsets"))?;

    // MLX scatter shape contract: updates.ndim = idx_ndim + a.ndim = 1 + 1 = 2 → [M, 1].
    let a_flat = a
        .flatten(None, None)
        .map_err(|_| Exception::custom("nd_scatter_add: flatten a"))?;
    let val_flat = values
        .reshape(&[m as i32, 1])
        .map_err(|_| Exception::custom("nd_scatter_add: reshape values [M,1]"))?;

    let result_flat = scatter_add(&a_flat, &[&flat_idx], &val_flat, &[0])
        .map_err(|e| Exception::custom(format!("nd_scatter_add: scatter_add: {:?}", e)))?;

    let a_shape_i32: Vec<i32> = a_shape_raw.to_vec();
    result_flat
        .reshape(&a_shape_i32)
        .map_err(|_| Exception::custom("nd_scatter_add: reshape result"))
}

/// GPU-native select-add (1-D indices).
///
/// Semantics: for each k in 0..K: `result[.., indices[k], ..] += values[.., k, ..]` along `dim`.
/// `indices` is 1-D [K]; `values.shape[dim] == K`.
///
/// Same flat-1D approach as `nd_scatter_add`.
pub fn nd_select_add(
    a: &Array,
    dim: usize,
    indices: &Array,
    values: &Array,
) -> Result<Array, Exception> {
    use mlx_rs::ops::indexing::take_axis;
    let a_shape_raw = a.shape();
    let val_shape_raw = values.shape();
    let ndim = val_shape_raw.len();

    let a_shape: Vec<usize> = a_shape_raw.iter().map(|&s| s as usize).collect();
    let val_shape: Vec<usize> = val_shape_raw.iter().map(|&s| s as usize).collect();
    let mut a_strides = vec![1usize; ndim];
    let mut v_strides = vec![1usize; ndim];
    for i in (0..ndim.saturating_sub(1)).rev() {
        a_strides[i] = a_strides[i + 1] * a_shape[i + 1];
        v_strides[i] = v_strides[i + 1] * val_shape[i + 1];
    }
    let m: usize = val_shape.iter().product();
    let k_size = val_shape[dim];

    // CPU-side: flat offset for non-dim axes.
    let cpu_offsets: Vec<i32> = (0..m)
        .map(|mi| {
            let mut off = 0i32;
            for d in 0..ndim {
                if d != dim {
                    let coord = ((mi / v_strides[d]) % val_shape[d]) as i32;
                    off += coord * a_strides[d] as i32;
                }
            }
            off
        })
        .collect();
    let cpu_off_arr = Array::from_slice(&cpu_offsets, &[m as i32]);

    // CPU-side: which element of the 1-D indices array applies to each value position.
    let positions: Vec<i32> = (0..m)
        .map(|mi| ((mi / v_strides[dim]) % k_size) as i32)
        .collect();
    let pos_arr = Array::from_slice(&positions, &[m as i32]);

    // GPU: gather the 1-D index at each position, then scale by a_strides[dim].
    let indices_i32 = indices
        .as_type::<i32>()
        .map_err(|_| Exception::custom("nd_select_add: cast indices to i32"))?;
    let idx_expanded = take_axis(&indices_i32, &pos_arr, 0)
        .map_err(|_| Exception::custom("nd_select_add: take_axis"))?;
    let stride_scalar = Array::from_slice(&[a_strides[dim] as i32], &[1]);
    let dim_part = mlx_rs::ops::multiply(&idx_expanded, &stride_scalar)
        .map_err(|_| Exception::custom("nd_select_add: multiply stride"))?;
    let flat_idx = mlx_rs::ops::add(&cpu_off_arr, &dim_part)
        .map_err(|_| Exception::custom("nd_select_add: add offsets"))?;

    // MLX scatter shape contract: updates.ndim = idx_ndim + a.ndim = 1 + 1 = 2 → [M, 1].
    let a_flat = a
        .flatten(None, None)
        .map_err(|_| Exception::custom("nd_select_add: flatten a"))?;
    let val_flat = values
        .reshape(&[m as i32, 1])
        .map_err(|_| Exception::custom("nd_select_add: reshape values [M,1]"))?;

    let result_flat = scatter_add(&a_flat, &[&flat_idx], &val_flat, &[0])
        .map_err(|e| Exception::custom(format!("nd_select_add: scatter_add: {:?}", e)))?;

    let a_shape_i32: Vec<i32> = a_shape_raw.to_vec();
    result_flat
        .reshape(&a_shape_i32)
        .map_err(|_| Exception::custom("nd_select_add: reshape result"))
}

/// Compute C-order strides for the given shape.
pub fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let ndim = shape.len();
    let mut strides = vec![1usize; ndim];
    for i in (0..ndim.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// CPU-side scatter-add into `output` (as mutable Vec of i32).
///
/// `scatter_1d_indices` = true  → indices is 1-D with length `values_shape[dim]`
///                                (select_add semantics: 1-D index lookup)
/// `scatter_1d_indices` = false → indices has the same shape as values
///                                (scatter_add semantics: element-wise index)
#[deprecated(note = "Use nd_scatter_add / nd_select_add instead — GPU-native path")]
#[allow(dead_code)]
pub fn scatter_add_cpu_i32(
    output: &mut [i32],
    output_shape: &[usize],
    indices: &[i32],
    scatter_1d_indices: bool,
    values: &[i32],
    values_shape: &[usize],
    dim: usize,
) {
    let ndim = output_shape.len();
    let o_strides = compute_strides(output_shape);
    let v_strides = compute_strides(values_shape);
    let val_size: usize = values_shape.iter().product();

    for flat in 0..val_size {
        let scatter_pos = if scatter_1d_indices {
            // 1-D index: look up coordinate along `dim` in the 1-D indices array
            let k = if v_strides[dim] > 0 {
                (flat / v_strides[dim]) % values_shape[dim]
            } else {
                0
            };
            indices[k] as usize
        } else {
            indices[flat] as usize
        };

        let mut o_flat = 0usize;
        for d in 0..ndim {
            let coord = if v_strides[d] > 0 {
                (flat / v_strides[d]) % values_shape[d]
            } else {
                0
            };
            if d == dim {
                o_flat += scatter_pos * o_strides[d];
            } else {
                o_flat += coord * o_strides[d];
            }
        }
        output[o_flat] = output[o_flat].wrapping_add(values[flat]);
    }
}

/// CPU-side scatter-add into `output` (as mutable Vec of f32).
#[deprecated(note = "Use nd_scatter_add / nd_select_add instead — GPU-native path")]
#[allow(dead_code)]
pub fn scatter_add_cpu_f32(
    output: &mut [f32],
    output_shape: &[usize],
    indices: &[i32],
    scatter_1d_indices: bool,
    values: &[f32],
    values_shape: &[usize],
    dim: usize,
) {
    let ndim = output_shape.len();
    let o_strides = compute_strides(output_shape);
    let v_strides = compute_strides(values_shape);
    let val_size: usize = values_shape.iter().product();

    for flat in 0..val_size {
        let scatter_pos = if scatter_1d_indices {
            let k = if v_strides[dim] > 0 {
                (flat / v_strides[dim]) % values_shape[dim]
            } else {
                0
            };
            indices[k] as usize
        } else {
            indices[flat] as usize
        };

        let mut o_flat = 0usize;
        for d in 0..ndim {
            let coord = if v_strides[d] > 0 {
                (flat / v_strides[d]) % values_shape[d]
            } else {
                0
            };
            if d == dim {
                o_flat += scatter_pos * o_strides[d];
            } else {
                o_flat += coord * o_strides[d];
            }
        }
        output[o_flat] += values[flat];
    }
}
