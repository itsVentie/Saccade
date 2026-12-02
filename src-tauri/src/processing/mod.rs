use anyhow::{anyhow, Result};
use ndarray::Array4;

use crate::inference::types::DetectedFace;

pub mod blending;
pub mod detector;
pub mod inswapper;
pub mod nms;
pub mod scrfd;
pub mod transform;

const SCRFD_PIXEL_MEAN: f32 = 127.5;
const SCRFD_PIXEL_STD: f32 = 128.0;

#[derive(Debug, Clone, Copy)]
pub struct FrameTransform {
    pub scale: f32,
    pub original_width: u32,
    pub original_height: u32,
    pub resized_width: u32,
    pub resized_height: u32,
}

impl FrameTransform {
    pub fn restore_detections(&self, mut detections: Vec<DetectedFace>) -> Vec<DetectedFace> {
        let max_x = self.original_width as f32;
        let max_y = self.original_height as f32;

        let max_landmark_x = self.original_width.saturating_sub(1) as f32;
        let max_landmark_y = self.original_height.saturating_sub(1) as f32;

        for face in &mut detections {
            face.bbox.x1 = (face.bbox.x1 / self.scale).clamp(0.0, max_x);

            face.bbox.y1 = (face.bbox.y1 / self.scale).clamp(0.0, max_y);

            face.bbox.x2 = (face.bbox.x2 / self.scale).clamp(0.0, max_x);

            face.bbox.y2 = (face.bbox.y2 / self.scale).clamp(0.0, max_y);

            if let Some(landmarks) = &mut face.landmarks {
                for point in &mut landmarks.points {
                    point.0 = (point.0 / self.scale).clamp(0.0, max_landmark_x);

                    point.1 = (point.1 / self.scale).clamp(0.0, max_landmark_y);
                }
            }
        }

        detections.retain(|face| face.bbox.x1 < face.bbox.x2 && face.bbox.y1 < face.bbox.y2);

        detections
    }
}

pub struct PreprocessedFrame {
    pub tensor: Array4<f32>,
    pub transform: FrameTransform,
}
pub fn preprocess_frame(
    raw_bytes: &[u8],
    width: u32,
    height: u32,
    target_width: usize,
    target_height: usize,
) -> Result<PreprocessedFrame> {
    if width == 0 || height == 0 {
        return Err(anyhow!("Source frame dimensions must be greater than zero"));
    }

    if target_width == 0 || target_height == 0 {
        return Err(anyhow!("Target frame dimensions must be greater than zero"));
    }

    let target_width_u32 =
        u32::try_from(target_width).map_err(|_| anyhow!("Target width exceeds u32"))?;

    let target_height_u32 =
        u32::try_from(target_height).map_err(|_| anyhow!("Target height exceeds u32"))?;

    let expected_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| anyhow!("Source frame buffer size overflow"))?;

    if raw_bytes.len() != expected_len {
        return Err(anyhow!(
            "Invalid RGBA frame buffer length: expected {}, got {}",
            expected_len,
            raw_bytes.len()
        ));
    }

    let image = image::RgbaImage::from_raw(width, height, raw_bytes.to_vec())
        .ok_or_else(|| anyhow!("Failed to construct RGBA image from frame buffer"))?;

    let source_ratio = height as f64 / width as f64;
    let target_ratio = target_height_u32 as f64 / target_width_u32 as f64;

    let (resized_width, resized_height) = if source_ratio > target_ratio {
        let resized_width = (target_height_u32 as f64 / source_ratio).floor() as u32;

        (resized_width.clamp(1, target_width_u32), target_height_u32)
    } else {
        let resized_height = (target_width_u32 as f64 * source_ratio).floor() as u32;

        (target_width_u32, resized_height.clamp(1, target_height_u32))
    };

    let scale = resized_height as f32 / height as f32;

    if !scale.is_finite() || scale <= 0.0 {
        return Err(anyhow!("Invalid preprocessing scale"));
    }

    let resized = image::imageops::resize(
        &image,
        resized_width,
        resized_height,
        image::imageops::FilterType::Triangle,
    );

    let padding_value = (0.0 - SCRFD_PIXEL_MEAN) / SCRFD_PIXEL_STD;

    let mut tensor = Array4::<f32>::from_elem((1, 3, target_height, target_width), padding_value);

    for y in 0..resized_height as usize {
        for x in 0..resized_width as usize {
            let pixel = resized.get_pixel(x as u32, y as u32);

            tensor[[0, 0, y, x]] = (pixel[0] as f32 - SCRFD_PIXEL_MEAN) / SCRFD_PIXEL_STD;

            tensor[[0, 1, y, x]] = (pixel[1] as f32 - SCRFD_PIXEL_MEAN) / SCRFD_PIXEL_STD;

            tensor[[0, 2, y, x]] = (pixel[2] as f32 - SCRFD_PIXEL_MEAN) / SCRFD_PIXEL_STD;
        }
    }

    Ok(PreprocessedFrame {
        tensor,
        transform: FrameTransform {
            scale,
            original_width: width,
            original_height: height,
            resized_width,
            resized_height,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_preprocess_dimensions_and_normalization() {
        let width = 640;
        let height = 480;

        let fake_rgba_data = vec![255u8; (width * height * 4) as usize];

        let frame = preprocess_frame(&fake_rgba_data, width, height, 640, 640)
            .expect("Preprocessing failed");

        assert_eq!(frame.tensor.shape(), &[1, 3, 640, 640]);

        let expected_white = (255.0 - 127.5) / 128.0;

        let actual = frame.tensor[[0, 0, 0, 0]];

        assert!((actual - expected_white).abs() < 1e-6);

        assert_eq!(frame.transform.resized_width, 640);
        assert_eq!(frame.transform.resized_height, 480);
    }

    #[test]
    fn test_preprocess_letterbox_padding() {
        let width = 640;
        let height = 480;

        let fake_data = vec![255u8; (width * height * 4) as usize];

        let frame = preprocess_frame(&fake_data, width, height, 640, 640).unwrap();

        let black_padding = (0.0 - 127.5) / 128.0;

        assert!(frame.tensor[[0, 0, 100, 100]] > 0.0);

        assert!((frame.tensor[[0, 0, 600, 100]] - black_padding).abs() < 1e-6);

        assert!(frame.tensor[[0, 0, 100, 600]] > 0.0);
    }

    #[test]
    fn test_preprocess_uses_rgb_channel_order() {
        let pixel = vec![255u8, 127, 0, 255];

        let frame = preprocess_frame(&pixel, 1, 1, 1, 1).unwrap();

        let expected_r = (255.0 - 127.5) / 128.0;
        let expected_g = (127.0 - 127.5) / 128.0;
        let expected_b = (0.0 - 127.5) / 128.0;

        assert!((frame.tensor[[0, 0, 0, 0]] - expected_r).abs() < 1e-6);
        assert!((frame.tensor[[0, 1, 0, 0]] - expected_g).abs() < 1e-6);
        assert!((frame.tensor[[0, 2, 0, 0]] - expected_b).abs() < 1e-6);
    }

    #[test]
    fn test_restore_original_coordinates() {
        let data = vec![255u8; 1280 * 720 * 4];

        let frame = preprocess_frame(&data, 1280, 720, 640, 640).unwrap();

        assert_eq!(frame.transform.resized_width, 640);
        assert_eq!(frame.transform.resized_height, 360);

        let mut detections = vec![DetectedFace {
            bbox: crate::inference::types::BoundingBox {
                x1: 50.0,
                y1: 40.0,
                x2: 300.0,
                y2: 200.0,
                score: 0.95,
            },
            landmarks: Some(crate::inference::types::FaceLandmarks {
                points: [(100.0, 80.0); 5],
            }),
        }];

        detections = frame.transform.restore_detections(detections);

        assert_eq!(detections.len(), 1);

        let face = &detections[0];

        assert_eq!(face.bbox.x1, 100.0);
        assert_eq!(face.bbox.y1, 80.0);
        assert_eq!(face.bbox.x2, 600.0);
        assert_eq!(face.bbox.y2, 400.0);

        let landmarks = face.landmarks.as_ref().unwrap();

        assert_eq!(landmarks.points[0], (200.0, 160.0));
    }

    #[test]
    fn test_preprocess_rejects_invalid_buffer() {
        let invalid_data = vec![255u8; 15];

        let result = preprocess_frame(&invalid_data, 2, 2, 640, 640);

        assert!(result.is_err());
    }

    #[test]
    fn test_preprocess_rejects_zero_dimensions() {
        let result = preprocess_frame(&[], 0, 0, 640, 640);

        assert!(result.is_err());
    }

    #[test]
    fn test_preprocess_rejects_zero_target_size() {
        let data = vec![255u8; 4];

        let result = preprocess_frame(&data, 1, 1, 0, 640);

        assert!(result.is_err());
    }
}
