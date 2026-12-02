use ndarray::Array4;

pub const REFERENCE_LANDMARKS_128: [[f32; 2]; 5] = [
    [46.2946, 51.6963],
    [81.5318, 51.5014],
    [64.0252, 71.7366],
    [49.5493, 92.3655],
    [78.7299, 92.2041],
];

const OUTPUT_SIZE: usize = 128;
const MIN_DETERMINANT: f32 = 1e-7;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AffineMatrix2x3 {
    pub m: [f32; 6],
}

impl AffineMatrix2x3 {
    pub fn identity() -> Self {
        Self {
            m: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        }
    }

    pub fn transform_point(&self, point: [f32; 2]) -> [f32; 2] {
        let x = point[0];
        let y = point[1];

        [
            self.m[0] * x + self.m[1] * y + self.m[2],
            self.m[3] * x + self.m[4] * y + self.m[5],
        ]
    }

    pub fn invert(&self) -> Option<Self> {
        if self.m.iter().any(|value| !value.is_finite()) {
            return None;
        }

        let det = self.m[0] * self.m[4] - self.m[1] * self.m[3];

        if !det.is_finite() || det.abs() < MIN_DETERMINANT {
            return None;
        }

        let inv_det = 1.0 / det;

        let a = self.m[4] * inv_det;
        let b = -self.m[1] * inv_det;
        let c = -self.m[3] * inv_det;
        let d = self.m[0] * inv_det;

        let tx = -(a * self.m[2] + b * self.m[5]);
        let ty = -(c * self.m[2] + d * self.m[5]);

        let inverse = Self {
            m: [a, b, tx, c, d, ty],
        };

        if inverse.m.iter().all(|value| value.is_finite()) {
            Some(inverse)
        } else {
            None
        }
    }
}

pub fn estimate_similarity_transform(src_kps: &[[f32; 2]; 5]) -> Option<AffineMatrix2x3> {
    if src_kps.iter().flatten().any(|value| !value.is_finite()) {
        return None;
    }

    let mut src_mean = [0.0f32; 2];
    let mut dst_mean = [0.0f32; 2];

    for (src, dst) in src_kps.iter().zip(REFERENCE_LANDMARKS_128.iter()) {
        src_mean[0] += src[0];
        src_mean[1] += src[1];

        dst_mean[0] += dst[0];
        dst_mean[1] += dst[1];
    }

    for axis in 0..2 {
        src_mean[axis] /= 5.0;
        dst_mean[axis] /= 5.0;
    }

    let mut src_var = 0.0f32;

    let mut sxx = 0.0f32;
    let mut sxy = 0.0f32;
    let mut syx = 0.0f32;
    let mut syy = 0.0f32;

    for (src, dst) in src_kps.iter().zip(REFERENCE_LANDMARKS_128.iter()) {
        let sx = src[0] - src_mean[0];
        let sy = src[1] - src_mean[1];

        let dx = dst[0] - dst_mean[0];
        let dy = dst[1] - dst_mean[1];

        src_var += sx * sx + sy * sy;

        sxx += dx * sx;
        sxy += dx * sy;
        syx += dy * sx;
        syy += dy * sy;
    }

    if !src_var.is_finite() || src_var < MIN_DETERMINANT {
        return None;
    }

    let a_val = sxx + syy;
    let b_val = sxy - syx;

    let norm = (a_val * a_val + b_val * b_val).sqrt();

    if !norm.is_finite() || norm < MIN_DETERMINANT {
        return None;
    }

    let cos_t = a_val / norm;
    let sin_t = b_val / norm;

    let scale = norm / src_var;

    let a = scale * cos_t;
    let b = scale * sin_t;
    let c = -scale * sin_t;
    let d = scale * cos_t;

    let tx = dst_mean[0] - (a * src_mean[0] + b * src_mean[1]);
    let ty = dst_mean[1] - (c * src_mean[0] + d * src_mean[1]);

    let matrix = AffineMatrix2x3 {
        m: [a, b, tx, c, d, ty],
    };

    if matrix.m.iter().all(|value| value.is_finite()) {
        Some(matrix)
    } else {
        None
    }
}

fn sample_bilinear(
    input: &Array4<f32>,
    channel: usize,
    x: f32,
    y: f32,
    width: usize,
    height: usize,
) -> f32 {
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;

    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);

    let dx = x - x0 as f32;
    let dy = y - y0 as f32;

    let v00 = input[[0, channel, y0, x0]];
    let v01 = input[[0, channel, y0, x1]];
    let v10 = input[[0, channel, y1, x0]];
    let v11 = input[[0, channel, y1, x1]];

    let top = v00 * (1.0 - dx) + v01 * dx;
    let bottom = v10 * (1.0 - dx) + v11 * dx;

    top * (1.0 - dy) + bottom * dy
}

pub fn warp_affine_128(input: &Array4<f32>, matrix: &AffineMatrix2x3) -> Option<Array4<f32>> {
    let shape = input.shape();

    if shape.len() != 4 || shape[0] != 1 || shape[1] != 3 || shape[2] == 0 || shape[3] == 0 {
        return None;
    }

    let inverse = matrix.invert()?;

    let height = shape[2];
    let width = shape[3];

    let max_x = (width - 1) as f32;
    let max_y = (height - 1) as f32;

    let mut output = Array4::<f32>::zeros((1, 3, OUTPUT_SIZE, OUTPUT_SIZE));

    for y_dst in 0..OUTPUT_SIZE {
        for x_dst in 0..OUTPUT_SIZE {
            let source_point = inverse.transform_point([x_dst as f32, y_dst as f32]);

            let x_src = source_point[0];
            let y_src = source_point[1];

            if !x_src.is_finite()
                || !y_src.is_finite()
                || x_src < 0.0
                || y_src < 0.0
                || x_src > max_x
                || y_src > max_y
            {
                continue;
            }

            for channel in 0..3 {
                output[[0, channel, y_dst, x_dst]] =
                    sample_bilinear(input, channel, x_src, y_src, width, height);
            }
        }
    }

    Some(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_identity_transform() {
        let matrix = AffineMatrix2x3::identity();

        let point = [100.0, 50.0];
        let transformed = matrix.transform_point(point);

        assert_eq!(point, transformed);
    }

    #[test]
    fn test_matrix_inversion() {
        let matrix = AffineMatrix2x3 {
            m: [2.0, 0.5, 10.0, -0.5, 1.5, 5.0],
        };

        let inverse = matrix.invert().expect("Matrix must be invertible");

        let point = [30.0, 40.0];

        let transformed = matrix.transform_point(point);
        let restored = inverse.transform_point(transformed);

        assert!((point[0] - restored[0]).abs() < 1e-4);
        assert!((point[1] - restored[1]).abs() < 1e-4);
    }

    #[test]
    fn test_non_finite_matrix_rejected() {
        let matrix = AffineMatrix2x3 {
            m: [1.0, 0.0, f32::NAN, 0.0, 1.0, 0.0],
        };

        assert!(matrix.invert().is_none());
    }

    #[test]
    fn test_reference_landmarks_produce_identity_transform() {
        let matrix = estimate_similarity_transform(&REFERENCE_LANDMARKS_128)
            .expect("Reference landmarks must produce a valid transform");

        for (source, expected) in REFERENCE_LANDMARKS_128
            .iter()
            .zip(REFERENCE_LANDMARKS_128.iter())
        {
            let actual = matrix.transform_point(*source);

            assert!((actual[0] - expected[0]).abs() < 1e-3);
            assert!((actual[1] - expected[1]).abs() < 1e-3);
        }
    }

    #[test]
    fn test_similarity_transform_recovers_rotation_and_scale() {
        let expected = AffineMatrix2x3 {
            m: [1.2, 0.15, 12.0, -0.15, 1.2, -8.0],
        };

        let inverse = expected.invert().unwrap();

        let source_landmarks = REFERENCE_LANDMARKS_128.map(|point| inverse.transform_point(point));

        let estimated = estimate_similarity_transform(&source_landmarks)
            .expect("Transform estimation must succeed");

        for (source, destination) in source_landmarks.iter().zip(REFERENCE_LANDMARKS_128.iter()) {
            let actual = estimated.transform_point(*source);

            assert!((actual[0] - destination[0]).abs() < 1e-3);
            assert!((actual[1] - destination[1]).abs() < 1e-3);
        }
    }

    #[test]
    fn test_non_finite_landmarks_rejected() {
        let landmarks = [[f32::NAN, 10.0]; 5];

        assert!(estimate_similarity_transform(&landmarks).is_none());
    }

    #[test]
    fn test_degenerate_landmarks_rejected() {
        let landmarks = [[10.0, 10.0]; 5];

        assert!(estimate_similarity_transform(&landmarks).is_none());
    }

    #[test]
    fn test_identity_warp_preserves_all_pixels() {
        let input = Array4::<f32>::from_elem((1, 3, 128, 128), 0.5);

        let output = warp_affine_128(&input, &AffineMatrix2x3::identity())
            .expect("Identity warp must succeed");

        assert_eq!(output.shape(), &[1, 3, 128, 128]);

        assert_eq!(output[[0, 0, 0, 0]], 0.5);
        assert_eq!(output[[0, 1, 64, 64]], 0.5);
        assert_eq!(output[[0, 2, 127, 127]], 0.5);
    }

    #[test]
    fn test_invalid_input_shape_rejected() {
        let input = Array4::<f32>::zeros((1, 1, 128, 128));

        assert!(warp_affine_128(&input, &AffineMatrix2x3::identity()).is_none());
    }

    #[test]
    fn test_singular_matrix_rejected() {
        let input = Array4::<f32>::zeros((1, 3, 640, 640));

        let matrix = AffineMatrix2x3 {
            m: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };

        assert!(warp_affine_128(&input, &matrix).is_none());
    }
}
