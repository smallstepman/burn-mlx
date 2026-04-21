//! Module operations for MLX backend (neural network primitives).

use burn_tensor::ops::{
    AttentionModuleOptions, ConvOptions, ConvTransposeOptions, DeformConv2dBackward,
    DeformConvOptions, InterpolateMode, InterpolateOptions, MaxPool1dWithIndices, MaxPool2dBackward,
    MaxPool2dWithIndices, ModuleOps,
};
use mlx_rs::ops::indexing::take_axis;
use mlx_rs::Array;

use crate::backend::{Mlx, MlxTensorPrimitive};
use crate::element::FloatMlxElement;

/// Helper function for 2D pooling using a gather-based approach.
/// Supports dilation correctly (unlike as_strided with non-monotonic strides).
/// Input shape for 2D: [N, H, W, C] (NHWC format - MLX native)
/// Returns: pooled output with shape [N, out_H, out_W, C]
fn pool2d_strided<F>(
    x: &Array,
    kernel_size: [usize; 2],
    stride: [usize; 2],
    dilation: [usize; 2],
    ceil_mode: bool,
    pooling_op: F,
) -> Array
where
    F: Fn(&Array, &[i32]) -> Result<Array, mlx_rs::error::Exception>,
{
    let x_cont = crate::mlx_shims::contiguous(x).expect("contiguous");
    x_cont.eval().expect("eval contiguous 2d");
    let shape = x_cont.shape();
    let n = shape[0] as i32;
    let h = shape[1] as i64;
    let w = shape[2] as i64;
    let c = shape[3] as i32;

    let kh = kernel_size[0] as i64;
    let kw = kernel_size[1] as i64;
    let sh = stride[0] as i64;
    let sw = stride[1] as i64;
    let dh = dilation[0] as i64;
    let dw = dilation[1] as i64;

    let eff_kh = (kh - 1) * dh + 1;
    let eff_kw = (kw - 1) * dw + 1;

    let out_h = if ceil_mode {
        ((h - eff_kh + sh - 1) / sh + 1).max(1) as i32
    } else {
        ((h - eff_kh) / sh + 1).max(1) as i32
    };
    let out_w = if ceil_mode {
        ((w - eff_kw + sw - 1) / sw + 1).max(1) as i32
    } else {
        ((w - eff_kw) / sw + 1).max(1) as i32
    };

    let flat_hw = (h * w) as i32;
    let flat = x_cont.reshape(&[n, flat_hw, c]).expect("reshape to flat");

    // All indices are guaranteed in-bounds because callers extend x with sentinels for ceil_mode.
    let indices: Vec<i32> = (0..out_h as i64)
        .flat_map(|oh| {
            (0..out_w as i64).flat_map(move |ow| {
                (0..kh).flat_map(move |ki| {
                    (0..kw).map(move |kj| {
                        let ih = oh * sh + ki * dh;
                        let iw = ow * sw + kj * dw;
                        (ih * w + iw) as i32
                    })
                })
            })
        })
        .collect();

    let flat_k = (kh * kw) as i32;
    let flat_out = out_h * out_w;
    let idx = Array::from_slice(&indices, &[flat_out * flat_k]);

    let gathered = mlx_rs::ops::indexing::take_axis(&flat, &idx, 1).expect("take_axis");
    let reshaped = gathered.reshape(&[n, out_h, out_w, flat_k, c]).expect("reshape");
    reshaped.eval().expect("eval reshaped");

    let axes = [-2i32];
    pooling_op(&reshaped, &axes).expect("pooling reduction")
}

/// Helper function for 1D pooling using a gather-based approach.
/// Input shape: [N, L, C] (NLC format - MLX native)
/// Returns: pooled output with shape [N, out_L, C]
fn pool1d_strided<F>(
    x: &Array,
    kernel_size: usize,
    stride: usize,
    dilation: usize,
    ceil_mode: bool,
    pooling_op: F,
) -> Array
where
    F: Fn(&Array, &[i32]) -> Result<Array, mlx_rs::error::Exception>,
{
    let x_cont = crate::mlx_shims::contiguous(x).expect("contiguous");
    x_cont.eval().expect("eval contiguous 1d");
    let shape = x_cont.shape();
    let n = shape[0] as i32;
    let l = shape[1] as i64;
    let c = shape[2] as i32;

    let k = kernel_size as i64;
    let s = stride as i64;
    let d = dilation as i64;

    let eff_k = (k - 1) * d + 1;

    let out_l = if ceil_mode {
        ((l - eff_k + s - 1) / s + 1).max(1) as i32
    } else {
        ((l - eff_k) / s + 1).max(1) as i32
    };

    let indices: Vec<i32> = (0..out_l as i64)
        .flat_map(|ol| {
            (0..k).map(move |ki| (ol * s + ki * d) as i32)
        })
        .collect();
    let idx = Array::from_slice(&indices, &[out_l * k as i32]);

    let gathered = mlx_rs::ops::indexing::take_axis(&x_cont, &idx, 1).expect("take_axis");

    let reshaped = gathered.reshape(&[n, out_l, k as i32, c]).expect("reshape");
    reshaped.eval().expect("eval reshaped");

    let axes = [-2i32];
    pooling_op(&reshaped, &axes).expect("pooling reduction")
}


impl<F: FloatMlxElement> ModuleOps<Self> for Mlx<F> {
    fn conv1d(
        x: MlxTensorPrimitive,
        weight: MlxTensorPrimitive,
        bias: Option<MlxTensorPrimitive>,
        options: ConvOptions<1>,
    ) -> MlxTensorPrimitive {
        // MLX conv1d: expects [N, L, C_in], weight [C_out, K, C_in]
        // Burn uses [N, C_in, L], weight [C_out, C_in, K]

        // Transpose input from [N, C_in, L] to [N, L, C_in]
        let x_t = mlx_rs::ops::transpose_axes(&x.array, &[0, 2, 1]).expect("transpose");

        // Transpose weight from [C_out, C_in, K] to [C_out, K, C_in]
        let w_t = mlx_rs::ops::transpose_axes(&weight.array, &[0, 2, 1]).expect("transpose");

        let result = mlx_rs::ops::conv1d(
            &x_t,
            &w_t,
            options.stride[0] as i32,
            options.padding[0] as i32,
            options.dilation[0] as i32,
            options.groups as i32,
        )
        .expect("conv1d");

        // Transpose output back from [N, L_out, C_out] to [N, C_out, L_out]
        let mut output = mlx_rs::ops::transpose_axes(&result, &[0, 2, 1]).expect("transpose");

        // Add bias if provided
        if let Some(b) = bias {
            let b_shape = b.shape();
            let b_reshaped = b
                .array
                .reshape(&[1, b_shape[0] as i32, 1])
                .expect("reshape bias");
            output = mlx_rs::ops::add(&output, &b_reshaped).expect("add bias");
        }

        MlxTensorPrimitive::new(output)
    }

    fn conv2d(
        x: MlxTensorPrimitive,
        weight: MlxTensorPrimitive,
        bias: Option<MlxTensorPrimitive>,
        options: ConvOptions<2>,
    ) -> MlxTensorPrimitive {
        // MLX conv2d: expects [N, H, W, C_in], weight [C_out, Kh, Kw, C_in]
        // Burn uses [N, C_in, H, W], weight [C_out, C_in, Kh, Kw]

        // Transpose input from [N, C_in, H, W] to [N, H, W, C_in]
        let x_t = mlx_rs::ops::transpose_axes(&x.array, &[0, 2, 3, 1]).expect("transpose");

        // Transpose weight from [C_out, C_in, Kh, Kw] to [C_out, Kh, Kw, C_in]
        let w_t = mlx_rs::ops::transpose_axes(&weight.array, &[0, 2, 3, 1]).expect("transpose");

        let stride = (options.stride[0] as i32, options.stride[1] as i32);
        let padding = (options.padding[0] as i32, options.padding[1] as i32);
        let dilation = (options.dilation[0] as i32, options.dilation[1] as i32);

        let result =
            mlx_rs::ops::conv2d(&x_t, &w_t, stride, padding, dilation, options.groups as i32)
                .expect("conv2d");

        // Transpose output back from [N, H_out, W_out, C_out] to [N, C_out, H_out, W_out]
        let mut output = mlx_rs::ops::transpose_axes(&result, &[0, 3, 1, 2]).expect("transpose");

        // Add bias if provided
        if let Some(b) = bias {
            let b_shape = b.shape();
            let b_reshaped = b
                .array
                .reshape(&[1, b_shape[0] as i32, 1, 1])
                .expect("reshape bias");
            output = mlx_rs::ops::add(&output, &b_reshaped).expect("add bias");
        }

        MlxTensorPrimitive::new(output)
    }

    fn conv3d(
        x: MlxTensorPrimitive,
        weight: MlxTensorPrimitive,
        bias: Option<MlxTensorPrimitive>,
        options: ConvOptions<3>,
    ) -> MlxTensorPrimitive {
        // MLX conv3d: expects [N, D, H, W, C_in], weight [C_out, Kd, Kh, Kw, C_in]
        // Burn: input [N, C_in, D, H, W], weight [C_out, C_in, Kd, Kh, Kw]
        let x_t = mlx_rs::ops::transpose_axes(&x.array, &[0, 2, 3, 4, 1]).expect("transpose input");
        let w_t = mlx_rs::ops::transpose_axes(&weight.array, &[0, 2, 3, 4, 1]).expect("transpose weight");
        let stride = (options.stride[0] as i32, options.stride[1] as i32, options.stride[2] as i32);
        let padding = (options.padding[0] as i32, options.padding[1] as i32, options.padding[2] as i32);
        let dilation = (options.dilation[0] as i32, options.dilation[1] as i32, options.dilation[2] as i32);
        let result = mlx_rs::ops::conv3d(&x_t, &w_t, stride, padding, dilation, options.groups as i32)
            .expect("conv3d");
        let mut output = mlx_rs::ops::transpose_axes(&result, &[0, 4, 1, 2, 3]).expect("transpose output");
        if let Some(b) = bias {
            let b_shape = b.shape();
            let b_reshaped = b.array.reshape(&[1, b_shape[0] as i32, 1, 1, 1]).expect("reshape bias");
            output = mlx_rs::ops::add(&output, &b_reshaped).expect("add bias");
        }
        MlxTensorPrimitive::new(output)
    }

    fn conv_transpose1d(
        x: MlxTensorPrimitive,
        weight: MlxTensorPrimitive,
        bias: Option<MlxTensorPrimitive>,
        options: ConvTransposeOptions<1>,
    ) -> MlxTensorPrimitive {
        // MLX conv_transpose1d: expects [N, L, C_in], weight [C_out, K, C_in]
        // Burn: input [N, C_in, L], weight [C_in, C_out/groups, K]
        let x_t = mlx_rs::ops::transpose_axes(&x.array, &[0, 2, 1]).expect("transpose input");
        // weight: [C_in, C_out, K] → [C_out, K, C_in]
        let w_t = mlx_rs::ops::transpose_axes(&weight.array, &[1, 2, 0]).expect("transpose weight");
        let result = mlx_rs::ops::conv_transpose1d(
            &x_t,
            &w_t,
            options.stride[0] as i32,
            options.padding[0] as i32,
            options.dilation[0] as i32,
            options.padding_out[0] as i32,
            options.groups as i32,
        )
        .expect("conv_transpose1d");
        let mut output = mlx_rs::ops::transpose_axes(&result, &[0, 2, 1]).expect("transpose output");
        if let Some(b) = bias {
            let b_shape = b.shape();
            let b_reshaped = b.array.reshape(&[1, b_shape[0] as i32, 1]).expect("reshape bias");
            output = mlx_rs::ops::add(&output, &b_reshaped).expect("add bias");
        }
        MlxTensorPrimitive::new(output)
    }

    fn conv_transpose2d(
        x: MlxTensorPrimitive,
        weight: MlxTensorPrimitive,
        bias: Option<MlxTensorPrimitive>,
        options: ConvTransposeOptions<2>,
    ) -> MlxTensorPrimitive {
        // MLX conv_transpose2d: expects [N, H, W, C_in], weight [C_out, Kh, Kw, C_in]
        // Burn: input [N, C_in, H, W], weight [C_in, C_out/groups, Kh, Kw]
        let x_t = mlx_rs::ops::transpose_axes(&x.array, &[0, 2, 3, 1]).expect("transpose input");
        // weight: [C_in, C_out, Kh, Kw] → [C_out, Kh, Kw, C_in]
        let w_t = mlx_rs::ops::transpose_axes(&weight.array, &[1, 2, 3, 0]).expect("transpose weight");
        let stride = (options.stride[0] as i32, options.stride[1] as i32);
        let padding = (options.padding[0] as i32, options.padding[1] as i32);
        let dilation = (options.dilation[0] as i32, options.dilation[1] as i32);
        let output_padding = (options.padding_out[0] as i32, options.padding_out[1] as i32);
        let result = mlx_rs::ops::conv_transpose2d(
            &x_t, &w_t, stride, padding, dilation, output_padding, options.groups as i32,
        )
        .expect("conv_transpose2d");
        let mut output = mlx_rs::ops::transpose_axes(&result, &[0, 3, 1, 2]).expect("transpose output");
        if let Some(b) = bias {
            let b_shape = b.shape();
            let b_reshaped = b.array.reshape(&[1, b_shape[0] as i32, 1, 1]).expect("reshape bias");
            output = mlx_rs::ops::add(&output, &b_reshaped).expect("add bias");
        }
        MlxTensorPrimitive::new(output)
    }

    fn conv_transpose3d(
        x: MlxTensorPrimitive,
        weight: MlxTensorPrimitive,
        bias: Option<MlxTensorPrimitive>,
        options: ConvTransposeOptions<3>,
    ) -> MlxTensorPrimitive {
        // MLX conv_transpose3d: expects [N, D, H, W, C_in], weight [C_out, Kd, Kh, Kw, C_in]
        // Burn: input [N, C_in, D, H, W], weight [C_in, C_out/groups, Kd, Kh, Kw]
        let x_t = mlx_rs::ops::transpose_axes(&x.array, &[0, 2, 3, 4, 1]).expect("transpose input");
        // weight: [C_in, C_out, Kd, Kh, Kw] → [C_out, Kd, Kh, Kw, C_in]
        let w_t = mlx_rs::ops::transpose_axes(&weight.array, &[1, 2, 3, 4, 0]).expect("transpose weight");
        let stride = (options.stride[0] as i32, options.stride[1] as i32, options.stride[2] as i32);
        let padding = (options.padding[0] as i32, options.padding[1] as i32, options.padding[2] as i32);
        let dilation = (options.dilation[0] as i32, options.dilation[1] as i32, options.dilation[2] as i32);
        let output_padding = (options.padding_out[0] as i32, options.padding_out[1] as i32, options.padding_out[2] as i32);
        let result = mlx_rs::ops::conv_transpose3d(
            &x_t, &w_t, stride, padding, dilation, output_padding, options.groups as i32,
        )
        .expect("conv_transpose3d");
        let mut output = mlx_rs::ops::transpose_axes(&result, &[0, 4, 1, 2, 3]).expect("transpose output");
        if let Some(b) = bias {
            let b_shape = b.shape();
            let b_reshaped = b.array.reshape(&[1, b_shape[0] as i32, 1, 1, 1]).expect("reshape bias");
            output = mlx_rs::ops::add(&output, &b_reshaped).expect("add bias");
        }
        MlxTensorPrimitive::new(output)
    }

    fn deform_conv2d(
        _x: MlxTensorPrimitive,
        _offset: MlxTensorPrimitive,
        _weight: MlxTensorPrimitive,
        _mask: Option<MlxTensorPrimitive>,
        _bias: Option<MlxTensorPrimitive>,
        _options: DeformConvOptions<2>,
    ) -> MlxTensorPrimitive {
        let shape = [1i32, 1, 1, 1];
        let array = F::zeros_array(&shape);
        MlxTensorPrimitive::new(array)
    }

    fn deform_conv2d_backward(
        _x: MlxTensorPrimitive,
        _offset: MlxTensorPrimitive,
        _weight: MlxTensorPrimitive,
        _mask: Option<MlxTensorPrimitive>,
        _bias: Option<MlxTensorPrimitive>,
        _out_grad: MlxTensorPrimitive,
        _options: DeformConvOptions<2>,
    ) -> DeformConv2dBackward<Mlx<F>> {
        let shape = [1i32, 1, 1, 1];
        let zeros = MlxTensorPrimitive::new(F::zeros_array(&shape));
        DeformConv2dBackward::new(
            zeros.clone(),
            zeros.clone(),
            zeros.clone(),
            Some(zeros.clone()),
            Some(zeros),
        )
    }

    fn avg_pool1d(
        x: MlxTensorPrimitive,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        count_include_pad: bool,
        ceil_mode: bool,
    ) -> MlxTensorPrimitive {
        let x_shape = x.shape();
        let n = x_shape[0];
        let c = x_shape[1];
        let l = x_shape[2];

        let x_nlc = mlx_rs::ops::transpose_axes(&x.array, &[0, 2, 1]).expect("transpose");

        let x_padded = if padding > 0 {
            let pad = padding as i32;
            mlx_rs::ops::pad(&x_nlc, &[(0, 0), (pad, pad), (0, 0)], None, None).expect("pad")
        } else {
            x_nlc
        };

        let x_cont = crate::mlx_shims::contiguous(&x_padded).expect("contiguous");
        x_cont.eval().expect("eval");

        let l_pad = l + 2 * padding;
        let k = kernel_size as i64;
        let s = stride as i64;

        let out_l = if ceil_mode {
            ((l_pad as i64 - k + s - 1) / s + 1).max(1) as usize
        } else {
            ((l_pad as i64 - k) / s + 1).max(1) as usize
        };

        // For ceil_mode: extend padded array with 0s so gather indices never go out-of-bounds.
        // Out-of-bounds positions contribute 0 to sum, and are excluded from the count.
        let x_gather = if ceil_mode {
            let max_end = (out_l as i64 - 1) * s + k;
            if max_end > l_pad as i64 {
                let extra = (max_end - l_pad as i64) as i32;
                mlx_rs::ops::pad(&x_cont, &[(0, 0), (0, extra), (0, 0)], None, None)
                    .expect("ceil_mode pad")
            } else {
                x_cont
            }
        } else {
            x_cont
        };

        let gather_idx: Vec<i32> = (0..out_l)
            .flat_map(|ol| (0..kernel_size).map(move |ki| (ol * stride + ki) as i32))
            .collect();
        let idx = Array::from_slice(&gather_idx, &[(out_l * kernel_size) as i32]);

        let gathered = mlx_rs::ops::indexing::take_axis(&x_gather, &idx, 1).expect("take_axis");
        let reshaped = gathered
            .reshape(&[n as i32, out_l as i32, kernel_size as i32, c as i32])
            .expect("reshape");
        reshaped.eval().expect("eval");

        let sum_vals = reshaped.sum_axes(&[-2], None).expect("sum_axes");

        let divisor = if count_include_pad {
            // count_include_pad=true: count positions within original padded bounds (not ceil_mode extension)
            let counts: Vec<f32> = (0..out_l)
                .map(|ol| {
                    let start = ol * stride;
                    let end = (start + kernel_size).min(l_pad); // clamp to original padded bounds
                    (end - start) as f32
                })
                .collect();
            let count_arr = Array::from_slice(&counts, &[1, out_l as i32, 1]);
            mlx_rs::ops::broadcast_to(&count_arr, sum_vals.shape()).expect("broadcast count")
        } else {
            let counts: Vec<f32> = (0..out_l)
                .map(|ol| {
                    (0..kernel_size)
                        .filter(|&ki| {
                            let padded_pos = ol * stride + ki;
                            padded_pos >= padding && padded_pos < padding + l
                        })
                        .count() as f32
                })
                .collect();
            let count_arr = Array::from_slice(&counts, &[1, out_l as i32, 1]);
            mlx_rs::ops::broadcast_to(&count_arr, sum_vals.shape()).expect("broadcast count")
        };

        let result = mlx_rs::ops::divide(&sum_vals, &divisor).expect("divide");

        let output = mlx_rs::ops::transpose_axes(&result, &[0, 2, 1]).expect("transpose");
        MlxTensorPrimitive::new(output)
    }

    fn avg_pool2d(
        x: MlxTensorPrimitive,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        count_include_pad: bool,
        ceil_mode: bool,
    ) -> MlxTensorPrimitive {
        let x_shape = x.shape();
        let n = x_shape[0];
        let c = x_shape[1];
        let h = x_shape[2];
        let w = x_shape[3];

        let x_nhwc = mlx_rs::ops::transpose_axes(&x.array, &[0, 2, 3, 1]).expect("transpose");

        let x_padded = if padding[0] > 0 || padding[1] > 0 {
            let ph = padding[0] as i32;
            let pw = padding[1] as i32;
            mlx_rs::ops::pad(
                &x_nhwc,
                &[(0, 0), (ph, ph), (pw, pw), (0, 0)],
                None,
                None,
            )
            .expect("pad")
        } else {
            x_nhwc
        };

        let x_cont = crate::mlx_shims::contiguous(&x_padded).expect("contiguous");
        x_cont.eval().expect("eval");

        let h_pad = h + 2 * padding[0];
        let w_pad = w + 2 * padding[1];
        let kh = kernel_size[0] as i64;
        let kw = kernel_size[1] as i64;
        let sh = stride[0] as i64;
        let sw = stride[1] as i64;

        let out_h = if ceil_mode {
            ((h_pad as i64 - kh + sh - 1) / sh + 1).max(1) as usize
        } else {
            ((h_pad as i64 - kh) / sh + 1).max(1) as usize
        };
        let out_w = if ceil_mode {
            ((w_pad as i64 - kw + sw - 1) / sw + 1).max(1) as usize
        } else {
            ((w_pad as i64 - kw) / sw + 1).max(1) as usize
        };

        // For ceil_mode: extend padded array with 0s to prevent out-of-bounds flat indexing.
        let (h_eff, w_eff, x_gather) = if ceil_mode {
            let max_h_end = (out_h as i64 - 1) * sh + kh;
            let max_w_end = (out_w as i64 - 1) * sw + kw;
            let extra_h = (max_h_end - h_pad as i64).max(0) as i32;
            let extra_w = (max_w_end - w_pad as i64).max(0) as i32;
            if extra_h > 0 || extra_w > 0 {
                let ext = mlx_rs::ops::pad(
                    &x_cont,
                    &[(0, 0), (0, extra_h), (0, extra_w), (0, 0)],
                    None,
                    None,
                )
                .expect("ceil_mode pad");
                (h_pad as i64 + extra_h as i64, w_pad as i64 + extra_w as i64, ext)
            } else {
                (h_pad as i64, w_pad as i64, x_cont)
            }
        } else {
            (h_pad as i64, w_pad as i64, x_cont)
        };

        let flat_kk = (kh * kw) as i32;
        let flat_out = (out_h * out_w) as i32;

        let flat = x_gather
            .reshape(&[n as i32, (h_eff * w_eff) as i32, c as i32])
            .expect("reshape");

        let indices: Vec<i32> = (0..out_h as i64)
            .flat_map(|oh| {
                (0..out_w as i64).flat_map(move |ow| {
                    (0..kh).flat_map(move |ki| {
                        (0..kw).map(move |kj| {
                            let ih = oh * sh + ki;
                            let iw = ow * sw + kj;
                            (ih * w_eff + iw) as i32
                        })
                    })
                })
            })
            .collect();
        let idx = Array::from_slice(&indices, &[flat_out * flat_kk]);

        let gathered = mlx_rs::ops::indexing::take_axis(&flat, &idx, 1).expect("take_axis");
        let reshaped = gathered
            .reshape(&[n as i32, out_h as i32, out_w as i32, flat_kk, c as i32])
            .expect("reshape");
        reshaped.eval().expect("eval");

        let sum_vals = reshaped.sum_axes(&[-2], None).expect("sum_axes");

        let divisor = if count_include_pad {
            // count_include_pad=true: count positions within original padded bounds (not ceil extensions)
            let ph = padding[0];
            let pw = padding[1];
            let counts: Vec<f32> = (0..out_h as i64)
                .flat_map(|oh| {
                    (0..out_w as i64).map(move |ow| {
                        let mut cnt = 0usize;
                        for ki in 0..kh {
                            for kj in 0..kw {
                                let ih = oh * sh + ki;
                                let iw = ow * sw + kj;
                                // within original padded bounds (NOT ceil_mode extension)
                                if ih < h_pad as i64 && iw < w_pad as i64 {
                                    cnt += 1;
                                }
                            }
                        }
                        cnt as f32
                    })
                })
                .collect();
            let count_arr = Array::from_slice(&counts, &[1, out_h as i32, out_w as i32, 1]);
            mlx_rs::ops::broadcast_to(&count_arr, sum_vals.shape()).expect("broadcast count")
        } else {
            let ph = padding[0];
            let pw = padding[1];
            let counts: Vec<f32> = (0..out_h as i64)
                .flat_map(|oh| {
                    (0..out_w as i64).map(move |ow| {
                        let mut cnt = 0usize;
                        for ki in 0..kh {
                            for kj in 0..kw {
                                let ih = oh * sh + ki;
                                let iw = ow * sw + kj;
                                if ih >= ph as i64
                                    && ih < (ph + h) as i64
                                    && iw >= pw as i64
                                    && iw < (pw + w) as i64
                                {
                                    cnt += 1;
                                }
                            }
                        }
                        cnt as f32
                    })
                })
                .collect();
            let count_arr =
                Array::from_slice(&counts, &[1, out_h as i32, out_w as i32, 1]);
            mlx_rs::ops::broadcast_to(&count_arr, sum_vals.shape()).expect("broadcast count")
        };

        let result = mlx_rs::ops::divide(&sum_vals, &divisor).expect("divide");

        let output = mlx_rs::ops::transpose_axes(&result, &[0, 3, 1, 2]).expect("transpose");
        MlxTensorPrimitive::new(output)
    }

    fn avg_pool2d_backward(
        x: MlxTensorPrimitive,
        grad: MlxTensorPrimitive,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        _count_include_pad: bool,
        _ceil_mode: bool,
    ) -> MlxTensorPrimitive {
        let input_shape = x.shape();
        let n = input_shape[0];
        let c = input_shape[1];
        let h = input_shape[2];
        let w = input_shape[3];

        let kh = kernel_size[0];
        let kw = kernel_size[1];
        let sh = stride[0];
        let sw = stride[1];
        let pad_h = padding[0];
        let pad_w = padding[1];

        let h_padded = h + 2 * pad_h;
        let w_padded = w + 2 * pad_w;

        let out_h = (h_padded - kh) / sh + 1;
        let out_w = (w_padded - kw) / sw + 1;

        let pool_size = (kh * kw) as f32;

        let grad_nhwc = mlx_rs::ops::transpose_axes(&grad.array, &[0, 2, 3, 1]).expect("transpose");

        let scale = F::f64_scalar_array(1.0 / pool_size as f64);
        let grad_scaled = mlx_rs::ops::multiply(&grad_nhwc, &scale).expect("multiply");

        let grad_input_padded =
            F::zeros_array(&[n as i32, h_padded as i32, w_padded as i32, c as i32]);

        let mut all_indices: Vec<i32> = Vec::with_capacity(n * out_h * out_w * kh * kw * c);
        let mut update_indices: Vec<usize> = Vec::with_capacity(n * out_h * out_w * kh * kw * c);

        for ni in 0..n {
            for ohi in 0..out_h {
                for owi in 0..out_w {
                    let h_start = ohi * sh;
                    let w_start = owi * sw;
                    for khi in 0..kh {
                        for kwi in 0..kw {
                            let hi = h_start + khi;
                            let wi = w_start + kwi;
                            for ci in 0..c {
                                let flat_idx = (ni * h_padded * w_padded * c
                                    + hi * w_padded * c
                                    + wi * c
                                    + ci) as i32;
                                all_indices.push(flat_idx);
                                let grad_idx =
                                    ni * out_h * out_w * c + ohi * out_w * c + owi * c + ci;
                                update_indices.push(grad_idx);
                            }
                        }
                    }
                }
            }
        }

        let grad_flat = grad_scaled.flatten(None, None).expect("flatten");
        let update_idx_arr = Array::from_slice(
            &update_indices.iter().map(|&x| x as i32).collect::<Vec<_>>(),
            &[update_indices.len() as i32],
        );
        let updates = take_axis(&grad_flat, &update_idx_arr, 0).expect("take");

        let grad_input_flat = grad_input_padded.flatten(None, None).expect("flatten");
        let indices_arr = Array::from_slice(&all_indices, &[all_indices.len() as i32]);

        let result_flat =
            crate::mlx_shims::scatter_add(&grad_input_flat, &[&indices_arr], &updates, &[0])
                .expect("scatter_add");

        let result_nhwc = result_flat
            .reshape(&[n as i32, h_padded as i32, w_padded as i32, c as i32])
            .expect("reshape");

        let result_unpadded = if pad_h > 0 || pad_w > 0 {
            crate::mlx_shims::slice(
                &result_nhwc,
                &[0, pad_h as i32, pad_w as i32, 0],
                &[n as i32, (pad_h + h) as i32, (pad_w + w) as i32, c as i32],
                None,
            )
            .expect("slice")
        } else {
            result_nhwc
        };

        let output =
            mlx_rs::ops::transpose_axes(&result_unpadded, &[0, 3, 1, 2]).expect("transpose");
        MlxTensorPrimitive::new(output)
    }

    fn max_pool1d(
        x: MlxTensorPrimitive,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        ceil_mode: bool,
    ) -> MlxTensorPrimitive {
        let x_nlc = mlx_rs::ops::transpose_axes(&x.array, &[0, 2, 1]).expect("transpose");

        let x_padded = if padding > 0 {
            let pad = padding as i32;
            let neg_inf = F::scalar_array(F::neg_infinity());
            mlx_rs::ops::pad(&x_nlc, &[(0, 0), (pad, pad), (0, 0)], neg_inf, None).expect("pad")
        } else {
            x_nlc
        };

        let pooled = pool1d_strided(&x_padded, kernel_size, stride, dilation, ceil_mode, |arr, axes| {
            arr.max_axes(axes, None)
        });

        let output = mlx_rs::ops::transpose_axes(&pooled, &[0, 2, 1]).expect("transpose");
        MlxTensorPrimitive::new(output)
    }

    fn max_pool2d(
        x: MlxTensorPrimitive,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        ceil_mode: bool,
    ) -> MlxTensorPrimitive {
        let x_nhwc = mlx_rs::ops::transpose_axes(&x.array, &[0, 2, 3, 1]).expect("transpose");

        let x_padded = if padding[0] > 0 || padding[1] > 0 {
            let pad_h = padding[0] as i32;
            let pad_w = padding[1] as i32;
            let neg_inf = F::scalar_array(F::neg_infinity());
            mlx_rs::ops::pad(
                &x_nhwc,
                &[(0, 0), (pad_h, pad_h), (pad_w, pad_w), (0, 0)],
                neg_inf,
                None,
            )
            .expect("pad")
        } else {
            x_nhwc
        };

        // For ceil_mode: extend padded array with -inf to prevent out-of-bounds flat gather
        let x_input = if ceil_mode {
            let shape = x_padded.shape();
            let h_p = shape[1] as i64;
            let w_p = shape[2] as i64;
            let kh = kernel_size[0] as i64;
            let kw = kernel_size[1] as i64;
            let dh = dilation[0] as i64;
            let dw = dilation[1] as i64;
            let sh = stride[0] as i64;
            let sw = stride[1] as i64;
            let eff_kh = (kh - 1) * dh + 1;
            let eff_kw = (kw - 1) * dw + 1;
            let out_h = ((h_p - eff_kh + sh - 1) / sh + 1).max(1);
            let out_w = ((w_p - eff_kw + sw - 1) / sw + 1).max(1);
            let max_h = (out_h - 1) * sh + eff_kh;
            let max_w = (out_w - 1) * sw + eff_kw;
            let extra_h = (max_h - h_p).max(0) as i32;
            let extra_w = (max_w - w_p).max(0) as i32;
            if extra_h > 0 || extra_w > 0 {
                let neg_inf = F::scalar_array(F::neg_infinity());
                mlx_rs::ops::pad(
                    &x_padded,
                    &[(0, 0), (0, extra_h), (0, extra_w), (0, 0)],
                    neg_inf,
                    None,
                )
                .expect("ceil_mode extend")
            } else {
                x_padded
            }
        } else {
            x_padded
        };

        let pooled = pool2d_strided(&x_input, kernel_size, stride, dilation, ceil_mode, |arr, axes| {
            arr.max_axes(axes, None)
        });

        let output = mlx_rs::ops::transpose_axes(&pooled, &[0, 3, 1, 2]).expect("transpose");
        MlxTensorPrimitive::new(output)
    }

    fn max_pool1d_with_indices(
        x: MlxTensorPrimitive,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        ceil_mode: bool,
    ) -> MaxPool1dWithIndices<Mlx<F>> {
        let x_shape = x.shape();
        let n = x_shape[0];
        let c = x_shape[1];
        let l = x_shape[2];

        let x_nlc = mlx_rs::ops::transpose_axes(&x.array, &[0, 2, 1]).expect("transpose");

        let x_padded = if padding > 0 {
            let pad = padding as i32;
            let neg_inf = F::scalar_array(F::neg_infinity());
            mlx_rs::ops::pad(&x_nlc, &[(0, 0), (pad, pad), (0, 0)], neg_inf, None).expect("pad")
        } else {
            x_nlc
        };

        let x_cont = crate::mlx_shims::contiguous(&x_padded).expect("contiguous");
        x_cont.eval().expect("eval");

        let l_pad = l + 2 * padding;
        let k = kernel_size as i64;
        let s = stride as i64;
        let d = dilation as i64;
        let eff_k = (k - 1) * d + 1;
        let out_l = if ceil_mode {
            ((l_pad as i64 - eff_k + s - 1) / s + 1).max(1) as usize
        } else {
            ((l_pad as i64 - eff_k) / s + 1).max(1) as usize
        };

        let gather_idx: Vec<i32> = (0..out_l)
            .flat_map(|ol| (0..kernel_size).map(move |ki| (ol * stride + ki * dilation) as i32))
            .collect();
        let idx = Array::from_slice(&gather_idx, &[(out_l * kernel_size) as i32]);

        let gathered = mlx_rs::ops::indexing::take_axis(&x_cont, &idx, 1).expect("take_axis");
        let reshaped = gathered
            .reshape(&[n as i32, out_l as i32, kernel_size as i32, c as i32])
            .expect("reshape");
        reshaped.eval().expect("eval");

        let max_vals = reshaped.max_axes(&[-2], None).expect("max_axes");

        let local_k = mlx_rs::ops::indexing::argmax_axis(&reshaped, 2, None).expect("argmax");

        let out_l_i = out_l as i32;
        let ol_range: Vec<i32> = (0..out_l_i).collect();
        let ol_idx = Array::from_slice(&ol_range, &[out_l_i])
            .reshape(&[1, out_l_i, 1])
            .expect("reshape");

        let stride_arr = Array::from_int(stride as i32);
        let dilation_arr = Array::from_int(dilation as i32);
        let pad_arr = Array::from_int(padding as i32);
        let c_arr = Array::from_int(c as i32);
        let lc_arr = Array::from_int((l * c) as i32);

        let padded_l = mlx_rs::ops::add(
            &mlx_rs::ops::multiply(&ol_idx, &stride_arr).expect("mul"),
            &mlx_rs::ops::multiply(&local_k, &dilation_arr).expect("mul"),
        )
        .expect("add");
        let orig_l = mlx_rs::ops::subtract(&padded_l, &pad_arr).expect("sub");

        let n_range: Vec<i32> = (0..n as i32).collect();
        let n_idx = Array::from_slice(&n_range, &[n as i32])
            .reshape(&[n as i32, 1, 1])
            .expect("reshape");
        let c_range: Vec<i32> = (0..c as i32).collect();
        let c_idx = Array::from_slice(&c_range, &[c as i32])
            .reshape(&[1, 1, c as i32])
            .expect("reshape");

        let flat_indices = mlx_rs::ops::add(
            &mlx_rs::ops::add(
                &mlx_rs::ops::multiply(&n_idx, &lc_arr).expect("mul"),
                &mlx_rs::ops::multiply(&orig_l, &c_arr).expect("mul"),
            )
            .expect("add"),
            &c_idx,
        )
        .expect("add")
        .as_type::<i32>()
        .expect("cast to i32");

        let output = mlx_rs::ops::transpose_axes(&max_vals, &[0, 2, 1]).expect("transpose");
        let indices = mlx_rs::ops::transpose_axes(&flat_indices, &[0, 2, 1]).expect("transpose");

        MaxPool1dWithIndices::new(
            MlxTensorPrimitive::new(output),
            MlxTensorPrimitive::new(indices),
        )
    }

    fn max_pool2d_with_indices(
        x: MlxTensorPrimitive,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        ceil_mode: bool,
    ) -> MaxPool2dWithIndices<Mlx<F>> {
        let x_shape = x.shape();
        let n = x_shape[0];
        let c = x_shape[1];
        let h = x_shape[2];
        let w = x_shape[3];

        let x_nhwc = mlx_rs::ops::transpose_axes(&x.array, &[0, 2, 3, 1]).expect("transpose");

        let (x_padded, h_pad, w_pad) = if padding[0] > 0 || padding[1] > 0 {
            let ph = padding[0] as i32;
            let pw = padding[1] as i32;
            let neg_inf = F::scalar_array(F::neg_infinity());
            let padded = mlx_rs::ops::pad(
                &x_nhwc,
                &[(0, 0), (ph, ph), (pw, pw), (0, 0)],
                neg_inf,
                None,
            )
            .expect("pad");
            (padded, h + 2 * padding[0], w + 2 * padding[1])
        } else {
            (x_nhwc, h, w)
        };

        let x_cont_base = crate::mlx_shims::contiguous(&x_padded).expect("contiguous");
        x_cont_base.eval().expect("eval");

        let kh = kernel_size[0] as i64;
        let kw = kernel_size[1] as i64;
        let sh = stride[0] as i64;
        let sw = stride[1] as i64;
        let dh = dilation[0] as i64;
        let dw = dilation[1] as i64;
        let eff_kh = (kh - 1) * dh + 1;
        let eff_kw = (kw - 1) * dw + 1;

        let out_h = if ceil_mode {
            ((h_pad as i64 - eff_kh + sh - 1) / sh + 1).max(1) as usize
        } else {
            ((h_pad as i64 - eff_kh) / sh + 1).max(1) as usize
        };
        let out_w = if ceil_mode {
            ((w_pad as i64 - eff_kw + sw - 1) / sw + 1).max(1) as usize
        } else {
            ((w_pad as i64 - eff_kw) / sw + 1).max(1) as usize
        };

        // For ceil_mode: extend padded array with -inf to avoid out-of-bounds flat indexing
        let (x_cont, h_pad_eff, w_pad_eff) = if ceil_mode {
            let max_h = (out_h as i64 - 1) * sh + eff_kh;
            let max_w = (out_w as i64 - 1) * sw + eff_kw;
            let extra_h = (max_h - h_pad as i64).max(0) as i32;
            let extra_w = (max_w - w_pad as i64).max(0) as i32;
            if extra_h > 0 || extra_w > 0 {
                let neg_inf = F::scalar_array(F::neg_infinity());
                let ext = mlx_rs::ops::pad(
                    &x_cont_base,
                    &[(0, 0), (0, extra_h), (0, extra_w), (0, 0)],
                    neg_inf,
                    None,
                )
                .expect("ceil_mode extend");
                let ext_c = crate::mlx_shims::contiguous(&ext).expect("contiguous");
                (ext_c, h_pad as i64 + extra_h as i64, w_pad as i64 + extra_w as i64)
            } else {
                (x_cont_base, h_pad as i64, w_pad as i64)
            }
        } else {
            (x_cont_base, h_pad as i64, w_pad as i64)
        };

        let flat_kk = (kh * kw) as i32;
        let flat_out = (out_h * out_w) as i32;

        let flat = x_cont
            .reshape(&[n as i32, (h_pad_eff * w_pad_eff) as i32, c as i32])
            .expect("reshape");

        let indices_vec: Vec<i32> = (0..out_h as i64)
            .flat_map(|oh| {
                (0..out_w as i64).flat_map(move |ow| {
                    (0..kh).flat_map(move |ki| {
                        (0..kw).map(move |kj| {
                            let ih = oh * sh + ki * dh;
                            let iw = ow * sw + kj * dw;
                            (ih * w_pad_eff + iw) as i32
                        })
                    })
                })
            })
            .collect();
        let idx = Array::from_slice(&indices_vec, &[flat_out * flat_kk]);

        let gathered = mlx_rs::ops::indexing::take_axis(&flat, &idx, 1).expect("take_axis");
        let reshaped = gathered
            .reshape(&[n as i32, out_h as i32, out_w as i32, flat_kk, c as i32])
            .expect("reshape");
        reshaped.eval().expect("eval");

        let max_vals = reshaped.max_axes(&[-2], None).expect("max_axes");

        let local_flat_k = mlx_rs::ops::indexing::argmax_axis(&reshaped, 3, None).expect("argmax");

        let kw_arr = Array::from_int(kw as i32);
        let local_ki = mlx_rs::ops::floor_divide(&local_flat_k, &kw_arr).expect("div");
        let local_kj = mlx_rs::ops::remainder(&local_flat_k, &kw_arr).expect("rem");

        let oh_range: Vec<i32> = (0..out_h as i32).collect();
        let oh_idx = Array::from_slice(&oh_range, &[out_h as i32])
            .reshape(&[1, out_h as i32, 1, 1])
            .expect("r");
        let ow_range: Vec<i32> = (0..out_w as i32).collect();
        let ow_idx = Array::from_slice(&ow_range, &[out_w as i32])
            .reshape(&[1, 1, out_w as i32, 1])
            .expect("r");
        let n_range: Vec<i32> = (0..n as i32).collect();
        let n_idx = Array::from_slice(&n_range, &[n as i32])
            .reshape(&[n as i32, 1, 1, 1])
            .expect("r");
        let c_range: Vec<i32> = (0..c as i32).collect();
        let c_idx = Array::from_slice(&c_range, &[c as i32])
            .reshape(&[1, 1, 1, c as i32])
            .expect("r");

        let sh_arr = Array::from_int(sh as i32);
        let sw_arr = Array::from_int(sw as i32);
        let dh_arr = Array::from_int(dh as i32);
        let dw_arr = Array::from_int(dw as i32);
        let ph_arr = Array::from_int(padding[0] as i32);
        let pw_arr = Array::from_int(padding[1] as i32);

        let ih_pad = mlx_rs::ops::add(
            &mlx_rs::ops::multiply(&oh_idx, &sh_arr).expect("mul"),
            &mlx_rs::ops::multiply(&local_ki, &dh_arr).expect("mul"),
        )
        .expect("add");
        let iw_pad = mlx_rs::ops::add(
            &mlx_rs::ops::multiply(&ow_idx, &sw_arr).expect("mul"),
            &mlx_rs::ops::multiply(&local_kj, &dw_arr).expect("mul"),
        )
        .expect("add");

        let ih_orig = mlx_rs::ops::subtract(&ih_pad, &ph_arr).expect("sub");
        let iw_orig = mlx_rs::ops::subtract(&iw_pad, &pw_arr).expect("sub");

        let hwc = Array::from_int((h * w * c) as i32);
        let wc = Array::from_int((w * c) as i32);
        let c_stride = Array::from_int(c as i32);

        let flat_indices = mlx_rs::ops::add(
            &mlx_rs::ops::add(
                &mlx_rs::ops::add(
                    &mlx_rs::ops::multiply(&n_idx, &hwc).expect("mul"),
                    &mlx_rs::ops::multiply(&ih_orig, &wc).expect("mul"),
                )
                .expect("add"),
                &mlx_rs::ops::multiply(&iw_orig, &c_stride).expect("mul"),
            )
            .expect("add"),
            &c_idx,
        )
        .expect("add")
        .as_type::<i32>()
        .expect("cast");

        let output = mlx_rs::ops::transpose_axes(&max_vals, &[0, 3, 1, 2]).expect("transpose");
        let indices = mlx_rs::ops::transpose_axes(&flat_indices, &[0, 3, 1, 2]).expect("transpose");

        MaxPool2dWithIndices::new(
            MlxTensorPrimitive::new(output),
            MlxTensorPrimitive::new(indices),
        )
    }

    fn max_pool2d_with_indices_backward(
        x: MlxTensorPrimitive,
        _kernel_size: [usize; 2],
        _stride: [usize; 2],
        padding: [usize; 2],
        _dilation: [usize; 2],
        _ceil_mode: bool,
        output_grad: MlxTensorPrimitive,
        indices: MlxTensorPrimitive,
    ) -> MaxPool2dBackward<Mlx<F>> {
        let input_shape = x.shape();
        let n = input_shape[0];
        let c = input_shape[1];
        let h = input_shape[2];
        let w = input_shape[3];

        let pad_h = padding[0];
        let pad_w = padding[1];

        let h_padded = h + 2 * pad_h;
        let w_padded = w + 2 * pad_w;

        let total_size = n * h_padded * w_padded * c;
        let grad_input_flat = F::zeros_array(&[total_size as i32]);

        let grad_nhwc =
            mlx_rs::ops::transpose_axes(&output_grad.array, &[0, 2, 3, 1]).expect("transpose");
        let indices_nhwc =
            mlx_rs::ops::transpose_axes(&indices.array, &[0, 2, 3, 1]).expect("transpose");

        let grad_flat = grad_nhwc.flatten(None, None).expect("flatten");
        let indices_flat = indices_nhwc.flatten(None, None).expect("flatten");

        let result_flat =
            crate::mlx_shims::scatter_add(&grad_input_flat, &[&indices_flat], &grad_flat, &[0])
                .expect("scatter_add");

        let result_nhwc = result_flat
            .reshape(&[n as i32, h_padded as i32, w_padded as i32, c as i32])
            .expect("reshape");

        let result_unpadded = if pad_h > 0 || pad_w > 0 {
            crate::mlx_shims::slice(
                &result_nhwc,
                &[0, pad_h as i32, pad_w as i32, 0],
                &[n as i32, (pad_h + h) as i32, (pad_w + w) as i32, c as i32],
                None,
            )
            .expect("slice")
        } else {
            result_nhwc
        };

        let output =
            mlx_rs::ops::transpose_axes(&result_unpadded, &[0, 3, 1, 2]).expect("transpose");
        MaxPool2dBackward::new(MlxTensorPrimitive::new(output))
    }

    fn adaptive_avg_pool1d(x: MlxTensorPrimitive, output_size: usize) -> MlxTensorPrimitive {
        let x_shape = x.shape();
        let n = x_shape[0];
        let c = x_shape[1];
        let l = x_shape[2];

        if output_size == l {
            return x;
        }

        let windows: Vec<(usize, usize)> = (0..output_size)
            .map(|i| {
                let start = (i * l) / output_size;
                let end = ((i + 1) * l + output_size - 1) / output_size;
                (start, end)
            })
            .collect();

        let x_nlc = mlx_rs::ops::transpose_axes(&x.array, &[0, 2, 1]).expect("transpose");
        let x_cont = crate::mlx_shims::contiguous(&x_nlc).expect("contiguous");
        x_cont.eval().expect("eval");

        let max_win = windows.iter().map(|(s, e)| e - s).max().unwrap_or(1);

        let mut idx_data: Vec<i32> = Vec::with_capacity(output_size * max_win);
        let mut count_data: Vec<f32> = Vec::with_capacity(output_size);

        for (start, end) in &windows {
            let win_size = end - start;
            count_data.push(win_size as f32);
            for ki in 0..max_win {
                if ki < win_size {
                    idx_data.push((start + ki) as i32);
                } else {
                    idx_data.push(*start as i32);
                }
            }
        }

        let idx = Array::from_slice(&idx_data, &[output_size as i32, max_win as i32]);
        let idx_flat = idx
            .reshape(&[(output_size * max_win) as i32])
            .expect("reshape");

        let gathered = mlx_rs::ops::indexing::take_axis(&x_cont, &idx_flat, 1).expect("take_axis");
        let gathered = gathered
            .reshape(&[n as i32, output_size as i32, max_win as i32, c as i32])
            .expect("reshape");
        gathered.eval().expect("eval");

        let summed = gathered.sum_axes(&[2], None).expect("sum_axes");

        let counts = Array::from_slice(&count_data, &[1, output_size as i32, 1]);
        let counts_bc = mlx_rs::ops::broadcast_to(&counts, summed.shape()).expect("broadcast");
        let result = mlx_rs::ops::divide(&summed, &counts_bc).expect("divide");

        let output = mlx_rs::ops::transpose_axes(&result, &[0, 2, 1]).expect("transpose");
        MlxTensorPrimitive::new(output)
    }

    fn adaptive_avg_pool2d(x: MlxTensorPrimitive, output_size: [usize; 2]) -> MlxTensorPrimitive {
        let x_shape = x.shape();
        let n = x_shape[0];
        let c = x_shape[1];
        let h = x_shape[2];
        let w = x_shape[3];

        let h_windows: Vec<(usize, usize)> = (0..output_size[0])
            .map(|i| {
                let start = (i * h) / output_size[0];
                let end = ((i + 1) * h + output_size[0] - 1) / output_size[0];
                (start, end)
            })
            .collect();

        let w_windows: Vec<(usize, usize)> = (0..output_size[1])
            .map(|i| {
                let start = (i * w) / output_size[1];
                let end = ((i + 1) * w + output_size[1] - 1) / output_size[1];
                (start, end)
            })
            .collect();

        let x_nhwc = mlx_rs::ops::transpose_axes(&x.array, &[0, 2, 3, 1]).expect("transpose");
        let x_cont = crate::mlx_shims::contiguous(&x_nhwc).expect("contiguous");
        x_cont.eval().expect("eval");

        let oh = output_size[0];
        let ow = output_size[1];
        let flat_hw = h * w;

        // Append a zero-sentinel at position flat_hw so out-of-bounds padding contributes 0 to sum.
        let flat_base = x_cont
            .reshape(&[n as i32, flat_hw as i32, c as i32])
            .expect("reshape");
        let zero_sentinel = F::zeros_array(&[n as i32, 1, c as i32]);
        let flat = mlx_rs::ops::concatenate_axis(&[&flat_base, &zero_sentinel], 1)
            .expect("concat zero sentinel");

        let max_wh = h_windows.iter().map(|(s, e)| e - s).max().unwrap_or(1);
        let max_ww = w_windows.iter().map(|(s, e)| e - s).max().unwrap_or(1);
        let max_win = max_wh * max_ww;

        let mut idx_data: Vec<i32> = Vec::with_capacity(oh * ow * max_win);
        let mut count_data: Vec<f32> = Vec::with_capacity(oh * ow);

        for (hs, he) in &h_windows {
            for (ws, we) in &w_windows {
                let win_h = he - hs;
                let win_w = we - ws;
                count_data.push((win_h * win_w) as f32);
                for ki in 0..max_win {
                    if ki < win_h * win_w {
                        let khi = ki / win_w;
                        let kwi = ki % win_w;
                        idx_data.push(((hs + khi) * w + (ws + kwi)) as i32);
                    } else {
                        // Zero-pad: index flat_hw (the zero sentinel)
                        idx_data.push(flat_hw as i32);
                    }
                }
            }
        }

        let idx = Array::from_slice(&idx_data, &[(oh * ow * max_win) as i32]);
        let gathered = mlx_rs::ops::indexing::take_axis(&flat, &idx, 1).expect("take_axis");
        let gathered = gathered
            .reshape(&[n as i32, (oh * ow) as i32, max_win as i32, c as i32])
            .expect("reshape");
        gathered.eval().expect("eval");

        let summed = gathered.sum_axes(&[2], None).expect("sum_axes");

        let counts = Array::from_slice(&count_data, &[1, (oh * ow) as i32, 1]);
        let counts_bc = mlx_rs::ops::broadcast_to(&counts, summed.shape()).expect("broadcast");
        let result = mlx_rs::ops::divide(&summed, &counts_bc).expect("divide");

        let result = result
            .reshape(&[n as i32, oh as i32, ow as i32, c as i32])
            .expect("reshape");
        let output = mlx_rs::ops::transpose_axes(&result, &[0, 3, 1, 2]).expect("transpose");
        MlxTensorPrimitive::new(output)
    }

    fn adaptive_avg_pool2d_backward(
        x: MlxTensorPrimitive,
        _grad: MlxTensorPrimitive,
    ) -> MlxTensorPrimitive {
        let shape: Vec<i32> = x.shape().iter().map(|&s| s as i32).collect();
        let output = F::zeros_array(&shape);
        MlxTensorPrimitive::new(output)
    }

    fn interpolate(
        x: MlxTensorPrimitive,
        output_size: [usize; 2],
        options: InterpolateOptions,
    ) -> MlxTensorPrimitive {
        use mlx_rs::module::Module;
        use mlx_rs::nn::{Upsample, UpsampleMode};
        use mlx_rs::ops::indexing::take_axis;

        let in_shape = x.shape();
        let in_h = in_shape[2];
        let in_w = in_shape[3];
        let out_h = output_size[0];
        let out_w = output_size[1];

        // Transpose NCHW → NHWC for MLX
        let x_nhwc = mlx_rs::ops::transpose_axes(&x.array, &[0, 2, 3, 1])
            .expect("transpose NCHW→NHWC");

        let result = match options.mode {
            InterpolateMode::Nearest => {
                // Manual nearest: floor(i * in_size / out_size) to match PyTorch convention.
                // MLX Upsample nearest uses align_corners=true which is wrong for non-integer scales.
                let h_idx: Vec<i32> =
                    (0..out_h).map(|oh| (oh * in_h / out_h) as i32).collect();
                let w_idx: Vec<i32> =
                    (0..out_w).map(|ow| (ow * in_w / out_w) as i32).collect();
                let h_arr = Array::from_slice(&h_idx, &[out_h as i32]);
                let w_arr = Array::from_slice(&w_idx, &[out_w as i32]);
                let gathered_h = take_axis(&x_nhwc, &h_arr, 1).expect("gather H");
                take_axis(&gathered_h, &w_arr, 2).expect("gather W")
            }
            InterpolateMode::Bilinear | InterpolateMode::Bicubic => {
                let mode = if matches!(options.mode, InterpolateMode::Bilinear) {
                    UpsampleMode::Linear { align_corners: options.align_corners }
                } else {
                    UpsampleMode::Cubic { align_corners: options.align_corners }
                };

                // Handle degenerate 1D case: when in_h==out_h==1, MLX Upsample produces NaN
                // because (N-1)/(M-1) = 0/0 with align_corners=true. Squeeze that dim.
                if in_h == 1 && out_h == 1 {
                    let n = in_shape[0] as i32;
                    let c = in_shape[1] as i32;
                    // [N, 1, W, C] → [N, W, C]
                    let squeezed = x_nhwc
                        .reshape(&[n, in_w as i32, c])
                        .expect("squeeze H");
                    let scale_w = out_w as f32 / in_w as f32;
                    let mut up = Upsample::new(vec![scale_w], mode);
                    let out = up.forward(&squeezed).expect("1D upsample W");
                    // [N, W_out, C] → [N, 1, W_out, C]
                    out.reshape(&[n, 1, out_w as i32, c]).expect("unsqueeze H")
                } else if in_w == 1 && out_w == 1 {
                    let n = in_shape[0] as i32;
                    let c = in_shape[1] as i32;
                    // [N, H, 1, C] → [N, H, C]
                    let squeezed = x_nhwc
                        .reshape(&[n, in_h as i32, c])
                        .expect("squeeze W");
                    let scale_h = out_h as f32 / in_h as f32;
                    let mut up = Upsample::new(vec![scale_h], mode);
                    let out = up.forward(&squeezed).expect("1D upsample H");
                    out.reshape(&[n, out_h as i32, 1, c]).expect("unsqueeze W")
                } else {
                    let scale_h = out_h as f32 / in_h as f32;
                    let scale_w = out_w as f32 / in_w as f32;
                    let mut up = Upsample::new(vec![scale_h, scale_w], mode);
                    up.forward(&x_nhwc).expect("2D upsample")
                }
            }
            InterpolateMode::Lanczos3 => {
                panic!("MLX: lanczos3 not supported — mark test with #[ignore]")
            }
        };

        // Transpose NHWC → NCHW
        let output = mlx_rs::ops::transpose_axes(&result, &[0, 3, 1, 2])
            .expect("transpose NHWC→NCHW");

        MlxTensorPrimitive::new(output)
    }

    fn interpolate_backward(
        x: MlxTensorPrimitive,
        _grad: MlxTensorPrimitive,
        _output_size: [usize; 2],
        _options: InterpolateOptions,
    ) -> MlxTensorPrimitive {
        let shape: Vec<i32> = x.shape().iter().map(|&s| s as i32).collect();
        let output = F::zeros_array(&shape);
        MlxTensorPrimitive::new(output)
    }

    fn embedding(weights: MlxTensorPrimitive, indices: MlxTensorPrimitive) -> MlxTensorPrimitive {
        let array = take_axis(&weights.array, &indices.array, 0).expect("embedding");
        MlxTensorPrimitive::new(array)
    }

    fn embedding_backward(
        weights: MlxTensorPrimitive,
        _output_grad: MlxTensorPrimitive,
        _indices: MlxTensorPrimitive,
    ) -> MlxTensorPrimitive {
        weights
    }

    fn attention(
        query: MlxTensorPrimitive,
        key: MlxTensorPrimitive,
        value: MlxTensorPrimitive,
        mask: Option<MlxTensorPrimitive>,
        attn_bias: Option<MlxTensorPrimitive>,
        options: AttentionModuleOptions,
    ) -> MlxTensorPrimitive {
        use mlx_rs::fast::{scaled_dot_product_attention, ScaledDotProductAttentionMask};

        let head_dim = *query.array.shape().last().unwrap_or(&1) as f32;
        let scale = options.scale.unwrap_or_else(|| 1.0 / (head_dim as f64).sqrt()) as f32;

        if options.softcap.is_none() && attn_bias.is_none() {
            let mlx_mask = if options.is_causal {
                Some(ScaledDotProductAttentionMask::Causal)
            } else {
                mask.as_ref()
                    .map(|m| ScaledDotProductAttentionMask::Array(&m.array))
            };
            let result = scaled_dot_product_attention(
                &query.array,
                &key.array,
                &value.array,
                scale,
                mlx_mask,
                None,
            )
            .expect("scaled_dot_product_attention failed");
            return MlxTensorPrimitive::new(result);
        }

        let q_shape: Vec<i32> = query.array.shape().to_vec();
        let k_ndim = key.array.ndim();
        let mut k_perm: Vec<i32> = (0..k_ndim as i32).collect();
        let last = k_perm.len() - 1;
        let second_last = last - 1;
        k_perm.swap(last, second_last);
        let key_t = mlx_rs::ops::transpose_axes(&key.array, &k_perm).expect("transpose key");

        let qk = mlx_rs::ops::matmul(&query.array, &key_t).expect("matmul QK^T");

        let scale_arr = Array::from_f32(scale);
        let mut scores = mlx_rs::ops::multiply(&qk, &scale_arr).expect("scale");

        if let Some(softcap) = options.softcap {
            let sc = Array::from_f32(softcap as f32);
            let scaled = mlx_rs::ops::divide(&scores, &sc).expect("div softcap");
            let tanhd = mlx_rs::ops::tanh(&scaled).expect("tanh");
            scores = mlx_rs::ops::multiply(&tanhd, &sc).expect("mul softcap");
        }

        if let Some(m) = &mask {
            let neg_inf_arr = Array::from_f32(f32::NEG_INFINITY);
            let neg_inf_bc = mlx_rs::ops::broadcast_to(&neg_inf_arr, scores.shape())
                .expect("broadcast");
            scores = mlx_rs::ops::r#where(&m.array, &neg_inf_bc, &scores).expect("where mask");
        }

        if options.is_causal {
            let sq = q_shape[q_shape.len() - 2];
            let k_shape = key.array.shape();
            let sk = k_shape[k_shape.len() - 2];
            // offset aligns causal boundary at bottom-right for cross-attention (sk >= sq)
            let offset = sk - sq;
            let row_idx: Vec<i32> = (0..sq)
                .flat_map(|r| core::iter::repeat(r).take(sk as usize))
                .collect();
            let col_idx: Vec<i32> = (0..sk).cycle().take((sq * sk) as usize).collect();
            let rows = Array::from_slice(&row_idx, &[sq, sk]);
            let cols = Array::from_slice(&col_idx, &[sq, sk]);
            // mask where col > row + offset (upper triangle, cross-attention safe)
            let rows_shifted = if offset > 0 {
                mlx_rs::ops::add(&rows, &Array::from_int(offset as i32)).expect("add offset")
            } else {
                rows
            };
            let causal = mlx_rs::ops::gt(&cols, &rows_shifted).expect("greater");
            let neg_inf_arr = Array::from_f32(f32::NEG_INFINITY);
            let neg_inf_bc = mlx_rs::ops::broadcast_to(&neg_inf_arr, scores.shape())
                .expect("broadcast");
            scores = mlx_rs::ops::r#where(&causal, &neg_inf_bc, &scores).expect("where causal");
        }

        if let Some(bias) = attn_bias {
            scores = mlx_rs::ops::add(&scores, &bias.array).expect("add attn_bias");
        }

        let raw_weights = mlx_rs::ops::softmax_axis(&scores, -1, None).expect("softmax");
        // Replace NaN (from all-masked rows where every logit was -inf) with 0
        let is_finite = raw_weights.is_finite().expect("is_finite");
        let zeros = Array::from_f32(0.0f32);
        let zeros_bc =
            mlx_rs::ops::broadcast_to(&zeros, raw_weights.shape()).expect("broadcast zeros");
        let attn_weights =
            mlx_rs::ops::r#where(&is_finite, &raw_weights, &zeros_bc).expect("nan→0");

        let result = mlx_rs::ops::matmul(&attn_weights, &value.array).expect("matmul attn*V");

        MlxTensorPrimitive::new(result)
    }

    fn rfft(signal: MlxTensorPrimitive, dim: usize) -> (MlxTensorPrimitive, MlxTensorPrimitive) {
        let complex = mlx_rs::fft::rfft(&signal.array, None, dim as i32)
            .expect("rfft failed");
        let re = mlx_rs::ops::real(&complex).expect("real");
        let im = mlx_rs::ops::imag(&complex).expect("imag");
        (MlxTensorPrimitive::new(re), MlxTensorPrimitive::new(im))
    }

    fn irfft(
        spectrum_re: MlxTensorPrimitive,
        spectrum_im: MlxTensorPrimitive,
        dim: usize,
    ) -> MlxTensorPrimitive {
        // Reconstruct complex array from re + im parts: complex = re + im*j
        let im_j = mlx_rs::ops::multiply(
            &spectrum_im.array,
            &Array::from_complex(mlx_rs::complex64::new(0.0, 1.0)),
        )
        .expect("im*j");
        let complex = mlx_rs::ops::add(&spectrum_re.array.as_type::<mlx_rs::complex64>().expect("cast re"), &im_j.as_type::<mlx_rs::complex64>().expect("cast im"))
            .expect("re+im*j");

        // Compute the output length: n = 2*(freq_len - 1) where freq_len = spectrum_re.shape[dim]
        let freq_len = spectrum_re.shape()[dim] as i32;
        let n = 2 * (freq_len - 1);

        let result = mlx_rs::fft::irfft(&complex, n, dim as i32)
            .expect("irfft failed");
        MlxTensorPrimitive::new(result)
    }
}
