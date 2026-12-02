use crate::inference::types::BoundingBox;

pub fn calculate_iou(box_a: &BoundingBox, box_b: &BoundingBox) -> f32 {
    let coordinates = [
        box_a.x1, box_a.y1, box_a.x2, box_a.y2, box_b.x1, box_b.y1, box_b.x2, box_b.y2,
    ];

    if coordinates.iter().any(|value| !value.is_finite()) {
        return 0.0;
    }

    let x_a = box_a.x1.max(box_b.x1);
    let y_a = box_a.y1.max(box_b.y1);
    let x_b = box_a.x2.min(box_b.x2);
    let y_b = box_a.y2.min(box_b.y2);

    let inter_area = (x_b - x_a).max(0.0) * (y_b - y_a).max(0.0);

    if inter_area <= 0.0 {
        return 0.0;
    }

    let area_a = (box_a.x2 - box_a.x1).max(0.0) * (box_a.y2 - box_a.y1).max(0.0);

    let area_b = (box_b.x2 - box_b.x1).max(0.0) * (box_b.y2 - box_b.y1).max(0.0);

    let union_area = area_a + area_b - inter_area;

    if !union_area.is_finite() || union_area <= 0.0 {
        return 0.0;
    }

    inter_area / union_area
}

pub fn non_max_suppression(boxes: &[BoundingBox], iou_threshold: f32) -> Vec<usize> {
    if boxes.is_empty() || !iou_threshold.is_finite() || !(0.0..=1.0).contains(&iou_threshold) {
        return Vec::new();
    }

    let mut indices: Vec<usize> = (0..boxes.len()).collect();

    indices.sort_by(|&a, &b| {
        boxes[b]
            .score
            .partial_cmp(&boxes[a].score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut keep = Vec::new();

    while !indices.is_empty() {
        let current = indices.remove(0);

        keep.push(current);

        indices.retain(|&index| calculate_iou(&boxes[current], &boxes[index]) <= iou_threshold);
    }

    keep
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bbox(x1: f32, y1: f32, x2: f32, y2: f32, score: f32) -> BoundingBox {
        BoundingBox {
            x1,
            y1,
            x2,
            y2,
            score,
        }
    }

    #[test]
    fn test_iou_calculation() {
        let box_a = bbox(0.0, 0.0, 10.0, 10.0, 0.9);
        let box_b = bbox(5.0, 0.0, 15.0, 10.0, 0.8);

        let iou = calculate_iou(&box_a, &box_b);

        assert!((iou - 0.3333333).abs() < 1e-4);
    }

    #[test]
    fn test_nms_suppresses_overlapping_boxes() {
        let boxes = vec![
            bbox(10.0, 10.0, 100.0, 100.0, 0.95),
            bbox(12.0, 12.0, 102.0, 102.0, 0.80),
            bbox(300.0, 300.0, 400.0, 400.0, 0.85),
        ];

        let filtered = non_max_suppression(&boxes, 0.4);

        assert_eq!(filtered.len(), 2);

        assert!((boxes[filtered[0]].score - 0.95).abs() < f32::EPSILON);
        assert!((boxes[filtered[1]].score - 0.85).abs() < f32::EPSILON);
    }

    #[test]
    fn test_nms_handles_duplicate_scores() {
        let boxes = vec![
            bbox(10.0, 10.0, 100.0, 100.0, 0.9),
            bbox(10.0, 10.0, 100.0, 100.0, 0.9),
            bbox(300.0, 300.0, 400.0, 400.0, 0.9),
        ];

        let filtered = non_max_suppression(&boxes, 0.4);

        assert_eq!(filtered.len(), 2);
        assert!(filtered.contains(&2));

        let retained_duplicates = filtered
            .iter()
            .filter(|&&index| index == 0 || index == 1)
            .count();

        assert_eq!(retained_duplicates, 1);
    }

    #[test]
    fn test_nms_empty_input() {
        let boxes: Vec<BoundingBox> = Vec::new();

        assert!(non_max_suppression(&boxes, 0.4).is_empty());
    }

    #[test]
    fn test_nms_invalid_threshold() {
        let boxes = vec![bbox(0.0, 0.0, 10.0, 10.0, 0.9)];

        assert!(non_max_suppression(&boxes, f32::NAN).is_empty());
        assert!(non_max_suppression(&boxes, 1.5).is_empty());
    }
}
