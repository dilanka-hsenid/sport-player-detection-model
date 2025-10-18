import cv2
import torch
import numpy as np
from pathlib import Path
import json
from datetime import datetime
from ultralytics import YOLO
import matplotlib.pyplot as plt
from collections import defaultdict
import seaborn as sns
from sklearn.metrics import precision_recall_curve, average_precision_score
import warnings
warnings.filterwarnings('ignore')

class SportsPlayerTracker:
    def __init__(self, video_folder='videos', output_folder='output'):
        """
        Initialize the Sports Player Tracker with evaluation capabilities
        
        Args:
            video_folder: Path to folder containing video files
            output_folder: Path to save results
        """
        self.video_folder = Path(video_folder)
        self.output_folder = Path(output_folder)
        self.output_folder.mkdir(exist_ok=True)
        
        # Create subdirectories
        (self.output_folder / 'videos').mkdir(exist_ok=True)
        (self.output_folder / 'metrics').mkdir(exist_ok=True)
        (self.output_folder / 'graphs').mkdir(exist_ok=True)
        
        # Load YOLO models
        print("Loading YOLO detection model...")
        self.detection_model = YOLO('yolov8n.pt')
        
        print("Loading YOLO pose estimation model...")
        self.pose_model = YOLO('yolov8n-pose.pt')
        
        # Metrics storage
        self.all_video_metrics = []
        self.confidence_thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        
    def calculate_iou(self, box1, box2):
        """Calculate Intersection over Union between two boxes"""
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2
        
        # Calculate intersection
        xi_min = max(x1_min, x2_min)
        yi_min = max(y1_min, y2_min)
        xi_max = min(x1_max, x2_max)
        yi_max = min(y1_max, y2_max)
        
        if xi_max <= xi_min or yi_max <= yi_min:
            return 0.0
            
        intersection = (xi_max - xi_min) * (yi_max - yi_min)
        
        # Calculate union
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union = box1_area + box2_area - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def generate_pseudo_ground_truth(self, detections, confidence_threshold=0.7):
        """
        Generate pseudo ground truth from high-confidence detections
        This simulates having ground truth annotations
        """
        ground_truth = []
        for det in detections:
            if det['confidence'] >= confidence_threshold:
                ground_truth.append(det['box'])
        return ground_truth
    
    def calculate_metrics_at_threshold(self, all_predictions, all_ground_truths, 
                                      conf_threshold=0.5, iou_threshold=0.5):
        """
        Calculate precision, recall, F1 at a specific confidence threshold
        """
        true_positives = 0
        false_positives = 0
        false_negatives = 0
        
        for pred_frame, gt_frame in zip(all_predictions, all_ground_truths):
            # Filter predictions by confidence
            predictions = [p for p in pred_frame if p['confidence'] >= conf_threshold]
            ground_truths = gt_frame
            
            matched_gt = set()
            
            # Match predictions to ground truths
            for pred in predictions:
                best_iou = 0
                best_gt_idx = -1
                
                for gt_idx, gt in enumerate(ground_truths):
                    if gt_idx in matched_gt:
                        continue
                    iou = self.calculate_iou(pred['box'], gt)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gt_idx
                
                if best_iou >= iou_threshold:
                    true_positives += 1
                    matched_gt.add(best_gt_idx)
                else:
                    false_positives += 1
            
            # Unmatched ground truths are false negatives
            false_negatives += len(ground_truths) - len(matched_gt)
        
        # Calculate metrics
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'true_positives': true_positives,
            'false_positives': false_positives,
            'false_negatives': false_negatives
        }
    
    def calculate_map(self, all_predictions, all_ground_truths, iou_threshold=0.5):
        """Calculate mean Average Precision (mAP)"""
        all_confidences = []
        all_matches = []
        total_ground_truths = 0
        
        for pred_frame, gt_frame in zip(all_predictions, all_ground_truths):
            total_ground_truths += len(gt_frame)
            matched_gt = set()
            
            # Sort predictions by confidence
            predictions = sorted(pred_frame, key=lambda x: x['confidence'], reverse=True)
            
            for pred in predictions:
                all_confidences.append(pred['confidence'])
                
                best_iou = 0
                best_gt_idx = -1
                
                for gt_idx, gt in enumerate(gt_frame):
                    if gt_idx in matched_gt:
                        continue
                    iou = self.calculate_iou(pred['box'], gt)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gt_idx
                
                if best_iou >= iou_threshold and best_gt_idx not in matched_gt:
                    all_matches.append(1)  # True positive
                    matched_gt.add(best_gt_idx)
                else:
                    all_matches.append(0)  # False positive
        
        if not all_confidences:
            return 0.0, [], []
        
        # Calculate precision-recall curve
        sorted_indices = np.argsort(all_confidences)[::-1]
        sorted_matches = np.array(all_matches)[sorted_indices]
        
        tp_cumsum = np.cumsum(sorted_matches)
        fp_cumsum = np.cumsum(1 - sorted_matches)
        
        recalls = tp_cumsum / total_ground_truths if total_ground_truths > 0 else tp_cumsum
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum)
        
        # Calculate AP using 11-point interpolation
        ap = 0
        for t in np.arange(0, 1.1, 0.1):
            if np.sum(recalls >= t) == 0:
                p = 0
            else:
                p = np.max(precisions[recalls >= t])
            ap += p / 11
        
        return ap, precisions, recalls

    def process_video(self, video_path, save_output=True, show_keypoints=True):
        """
        Process a single video with comprehensive metrics
        """
        video_path = Path(video_path)
        print(f"\n{'='*60}")
        print(f"Processing: {video_path.name}")
        print(f"{'='*60}")
        
        cap = cv2.VideoCapture(str(video_path))
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Video Info: {width}x{height} @ {fps}fps, {total_frames} frames")
        
        # Setup video writer
        output_path = None
        writer = None
        if save_output:
            output_path = self.output_folder / 'videos' / f"tracked_{video_path.name}"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        # Storage for metrics
        frame_count = 0
        all_frame_predictions = []
        all_frame_ground_truths = []
        detection_confidences_per_frame = []
        pose_counts_per_frame = []
        processing_times = []
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            start_time = cv2.getTickCount()
            
            # Run detection
            det_results = self.detection_model(frame, classes=[0], verbose=False)[0]
            
            # Run pose estimation
            pose_result = self.pose_model(frame, verbose=False)[0]
            
            # Process detections
            frame_predictions = []
            detection_confidences = []
            
            annotated_frame = frame.copy()
            
            if len(det_results.boxes) > 0:
                for box in det_results.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    
                    frame_predictions.append({
                        'box': [x1, y1, x2, y2],
                        'confidence': conf
                    })
                    detection_confidences.append(conf)
                    
                    # Draw bounding box
                    color = (0, 255, 0) if conf > 0.5 else (0, 255, 255)
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(annotated_frame, f'P{len(frame_predictions)} {conf:.2f}',
                              (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Generate pseudo ground truth from high-confidence detections
            ground_truth = self.generate_pseudo_ground_truth(frame_predictions, confidence_threshold=0.7)
            
            # Process pose keypoints
            num_poses = 0
            if show_keypoints and pose_result.keypoints is not None:
                keypoints = pose_result.keypoints
                if keypoints.xy is not None and len(keypoints.xy) > 0:
                    num_poses = len(keypoints.xy)
                    
                    for person_kpts in keypoints.xy:
                        for kpt in person_kpts:
                            x, y = int(kpt[0]), int(kpt[1])
                            if x > 0 and y > 0:
                                cv2.circle(annotated_frame, (x, y), 3, (255, 0, 0), -1)
                        
                        connections = [
                            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
                            (5, 11), (6, 12), (11, 12),
                            (11, 13), (13, 15), (12, 14), (14, 16)
                        ]
                        
                        for conn in connections:
                            if conn[0] < len(person_kpts) and conn[1] < len(person_kpts):
                                pt1 = person_kpts[conn[0]]
                                pt2 = person_kpts[conn[1]]
                                if pt1[0] > 0 and pt1[1] > 0 and pt2[0] > 0 and pt2[1] > 0:
                                    cv2.line(annotated_frame,
                                           (int(pt1[0]), int(pt1[1])),
                                           (int(pt2[0]), int(pt2[1])),
                                           (0, 255, 255), 2)
            
            # Calculate processing time
            end_time = cv2.getTickCount()
            processing_time = (end_time - start_time) / cv2.getTickFrequency()
            processing_times.append(processing_time)
            
            # Add info overlay
            cv2.putText(annotated_frame, f'Frame: {frame_count}/{total_frames}',
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(annotated_frame, f'Detections: {len(frame_predictions)}',
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(annotated_frame, f'Poses: {num_poses}',
                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(annotated_frame, f'FPS: {1/processing_time:.1f}',
                       (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Store data
            all_frame_predictions.append(frame_predictions)
            all_frame_ground_truths.append(ground_truth)
            detection_confidences_per_frame.append(detection_confidences)
            pose_counts_per_frame.append(num_poses)
            
            if writer:
                writer.write(annotated_frame)
            
            if frame_count % 30 == 0:
                print(f"Processed {frame_count}/{total_frames} frames...")
        
        cap.release()
        if writer:
            writer.release()
        
        # Calculate comprehensive metrics
        video_metrics = self._calculate_comprehensive_metrics(
            video_path.name, 
            all_frame_predictions, 
            all_frame_ground_truths,
            detection_confidences_per_frame,
            pose_counts_per_frame,
            processing_times
        )
        
        self.all_video_metrics.append(video_metrics)
        
        # Save metrics and generate graphs
        self._save_video_metrics(video_path.name, video_metrics)
        self._generate_video_performance_graphs(video_path.name, video_metrics)
        
        print(f"\n✓ Completed: {video_path.name}")
        print(f"  - Precision: {video_metrics['metrics_at_0.5']['precision']:.3f}")
        print(f"  - Recall: {video_metrics['metrics_at_0.5']['recall']:.3f}")
        print(f"  - F1-Score: {video_metrics['metrics_at_0.5']['f1_score']:.3f}")
        print(f"  - mAP: {video_metrics['mAP']:.3f}")
        
        return video_metrics
    
    def _calculate_comprehensive_metrics(self, video_name, all_predictions, 
                                         all_ground_truths, confidences_per_frame,
                                         pose_counts, processing_times):
        """Calculate all performance metrics"""
        
        # Calculate metrics at different thresholds
        metrics_by_threshold = {}
        for threshold in self.confidence_thresholds:
            metrics = self.calculate_metrics_at_threshold(
                all_predictions, all_ground_truths, 
                conf_threshold=threshold, iou_threshold=0.5
            )
            metrics_by_threshold[f'threshold_{threshold}'] = metrics
        
        # Calculate mAP
        mAP, precisions, recalls = self.calculate_map(all_predictions, all_ground_truths)
        
        # Flatten confidences
        all_confidences = [conf for frame_confs in confidences_per_frame for conf in frame_confs]
        
        # Calculate detection statistics
        detections_per_frame = [len(preds) for preds in all_predictions]
        
        return {
            'video_name': video_name,
            'total_frames': len(all_predictions),
            'metrics_by_threshold': metrics_by_threshold,
            'metrics_at_0.5': metrics_by_threshold['threshold_0.5'],
            'mAP': mAP,
            'precision_recall_curve': {
                'precisions': precisions.tolist() if len(precisions) > 0 else [],
                'recalls': recalls.tolist() if len(recalls) > 0 else []
            },
            'confidence_distribution': {
                'mean': np.mean(all_confidences) if all_confidences else 0,
                'std': np.std(all_confidences) if all_confidences else 0,
                'min': np.min(all_confidences) if all_confidences else 0,
                'max': np.max(all_confidences) if all_confidences else 0,
                'all_confidences': all_confidences
            },
            'detection_statistics': {
                'mean_detections': np.mean(detections_per_frame),
                'std_detections': np.std(detections_per_frame),
                'max_detections': np.max(detections_per_frame),
                'detections_per_frame': detections_per_frame
            },
            'pose_statistics': {
                'mean_poses': np.mean(pose_counts),
                'std_poses': np.std(pose_counts),
                'pose_counts': pose_counts
            },
            'performance': {
                'avg_processing_time': np.mean(processing_times),
                'avg_fps': 1 / np.mean(processing_times) if np.mean(processing_times) > 0 else 0,
                'processing_times': processing_times
            }
        }
    
    def _generate_video_performance_graphs(self, video_name, metrics):
        """Generate performance graphs for a single video"""
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        video_stem = Path(video_name).stem
        fig.suptitle(f'Performance Analysis: {video_stem}', fontsize=16, fontweight='bold')
        
        # 1. Precision-Recall Curve
        ax1 = fig.add_subplot(gs[0, 0])
        if metrics['precision_recall_curve']['recalls']:
            ax1.plot(metrics['precision_recall_curve']['recalls'], 
                    metrics['precision_recall_curve']['precisions'], 
                    'b-', linewidth=2)
            ax1.fill_between(metrics['precision_recall_curve']['recalls'], 
                            metrics['precision_recall_curve']['precisions'], 
                            alpha=0.3)
        ax1.set_xlabel('Recall')
        ax1.set_ylabel('Precision')
        ax1.set_title(f'Precision-Recall Curve\nmAP = {metrics["mAP"]:.3f}')
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim([0, 1])
        ax1.set_ylim([0, 1])
        
        # 2. Metrics at Different Thresholds
        ax2 = fig.add_subplot(gs[0, 1])
        thresholds = self.confidence_thresholds
        precisions = [metrics['metrics_by_threshold'][f'threshold_{t}']['precision'] for t in thresholds]
        recalls = [metrics['metrics_by_threshold'][f'threshold_{t}']['recall'] for t in thresholds]
        f1_scores = [metrics['metrics_by_threshold'][f'threshold_{t}']['f1_score'] for t in thresholds]
        
        ax2.plot(thresholds, precisions, 'o-', label='Precision', linewidth=2, markersize=8)
        ax2.plot(thresholds, recalls, 's-', label='Recall', linewidth=2, markersize=8)
        ax2.plot(thresholds, f1_scores, '^-', label='F1-Score', linewidth=2, markersize=8)
        ax2.set_xlabel('Confidence Threshold')
        ax2.set_ylabel('Score')
        ax2.set_title('Metrics vs Confidence Threshold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim([0, 1])
        
        # 3. Confidence Distribution
        ax3 = fig.add_subplot(gs[0, 2])
        if metrics['confidence_distribution']['all_confidences']:
            ax3.hist(metrics['confidence_distribution']['all_confidences'], 
                    bins=30, color='steelblue', edgecolor='black', alpha=0.7)
            ax3.axvline(metrics['confidence_distribution']['mean'], 
                       color='red', linestyle='--', linewidth=2, 
                       label=f'Mean: {metrics["confidence_distribution"]["mean"]:.3f}')
        ax3.set_xlabel('Confidence Score')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Detection Confidence Distribution')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Detections Over Time
        ax4 = fig.add_subplot(gs[1, 0])
        frames = range(1, len(metrics['detection_statistics']['detections_per_frame']) + 1)
        ax4.plot(frames, metrics['detection_statistics']['detections_per_frame'], 
                'g-', linewidth=1.5, alpha=0.7)
        ax4.axhline(metrics['detection_statistics']['mean_detections'], 
                   color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {metrics["detection_statistics"]["mean_detections"]:.2f}')
        ax4.fill_between(frames, metrics['detection_statistics']['detections_per_frame'], 
                        alpha=0.3, color='green')
        ax4.set_xlabel('Frame Number')
        ax4.set_ylabel('Number of Detections')
        ax4.set_title('Player Detections Over Time')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. Confusion Matrix Style
        ax5 = fig.add_subplot(gs[1, 1])
        metrics_05 = metrics['metrics_at_0.5']
        confusion_data = np.array([
            [metrics_05['true_positives'], metrics_05['false_negatives']],
            [metrics_05['false_positives'], 0]
        ])
        sns.heatmap(confusion_data, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Predicted Positive', 'Predicted Negative'],
                   yticklabels=['Actual Positive', 'Actual Negative'],
                   ax=ax5, cbar_kws={'label': 'Count'})
        ax5.set_title('Detection Results (Threshold=0.5)')
        
        # 6. Pose Detection Over Time
        ax6 = fig.add_subplot(gs[1, 2])
        ax6.plot(frames, metrics['pose_statistics']['pose_counts'], 
                'coral', linewidth=1.5, alpha=0.7)
        ax6.axhline(metrics['pose_statistics']['mean_poses'], 
                   color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {metrics["pose_statistics"]["mean_poses"]:.2f}')
        ax6.fill_between(frames, metrics['pose_statistics']['pose_counts'], 
                        alpha=0.3, color='coral')
        ax6.set_xlabel('Frame Number')
        ax6.set_ylabel('Number of Poses')
        ax6.set_title('Pose Detections Over Time')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        
        # 7. Processing Time
        ax7 = fig.add_subplot(gs[2, 0])
        ax7.plot(frames, [t * 1000 for t in metrics['performance']['processing_times']], 
                'purple', linewidth=1.5, alpha=0.7)
        ax7.axhline(metrics['performance']['avg_processing_time'] * 1000, 
                   color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {metrics["performance"]["avg_processing_time"]*1000:.2f}ms')
        ax7.set_xlabel('Frame Number')
        ax7.set_ylabel('Processing Time (ms)')
        ax7.set_title(f'Processing Performance (Avg FPS: {metrics["performance"]["avg_fps"]:.1f})')
        ax7.legend()
        ax7.grid(True, alpha=0.3)
        
        # 8. Performance Metrics Summary
        ax8 = fig.add_subplot(gs[2, 1])
        ax8.axis('off')
        summary_text = f"""
        PERFORMANCE SUMMARY
        {'='*40}
        
        Detection Metrics (Threshold=0.5):
        • Precision: {metrics_05['precision']:.3f}
        • Recall: {metrics_05['recall']:.3f}
        • F1-Score: {metrics_05['f1_score']:.3f}
        • mAP@0.5: {metrics['mAP']:.3f}
        
        Detection Statistics:
        • Avg Detections: {metrics['detection_statistics']['mean_detections']:.2f}
        • Max Detections: {metrics['detection_statistics']['max_detections']}
        • Std Detections: {metrics['detection_statistics']['std_detections']:.2f}
        
        Pose Statistics:
        • Avg Poses: {metrics['pose_statistics']['mean_poses']:.2f}
        
        Performance:
        • Avg FPS: {metrics['performance']['avg_fps']:.1f}
        • Avg Time: {metrics['performance']['avg_processing_time']*1000:.2f}ms
        """
        ax8.text(0.1, 0.5, summary_text, fontsize=10, family='monospace',
                verticalalignment='center')
        
        # 9. ROC-style curve
        ax9 = fig.add_subplot(gs[2, 2])
        tpr = [metrics['metrics_by_threshold'][f'threshold_{t}']['recall'] for t in thresholds]
        fpr = [1 - metrics['metrics_by_threshold'][f'threshold_{t}']['precision'] for t in thresholds]
        ax9.plot(fpr, tpr, 'b-o', linewidth=2, markersize=8)
        ax9.plot([0, 1], [0, 1], 'r--', linewidth=2, alpha=0.5)
        ax9.set_xlabel('False Positive Rate (1 - Precision)')
        ax9.set_ylabel('True Positive Rate (Recall)')
        ax9.set_title('ROC-style Curve')
        ax9.grid(True, alpha=0.3)
        ax9.set_xlim([0, 1])
        ax9.set_ylim([0, 1])
        
        plt.savefig(self.output_folder / 'graphs' / f'{video_stem}_performance.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Performance graphs saved: {video_stem}_performance.png")
    
    def _save_video_metrics(self, video_name, metrics):
        """Save metrics to JSON file"""
        metrics_file = self.output_folder / 'metrics' / f"{Path(video_name).stem}_metrics.json"
        
        # Create a copy for JSON serialization
        json_metrics = {}
        for key, value in metrics.items():
            if isinstance(value, (np.integer, np.floating)):
                json_metrics[key] = float(value)
            elif isinstance(value, np.ndarray):
                json_metrics[key] = value.tolist()
            elif isinstance(value, dict):
                json_metrics[key] = {}
                for k, v in value.items():
                    if isinstance(v, (np.integer, np.floating)):
                        json_metrics[key][k] = float(v)
                    elif isinstance(v, np.ndarray):
                        json_metrics[key][k] = v.tolist()
                    elif isinstance(v, list) and len(v) > 0 and isinstance(v[0], (np.integer, np.floating)):
                        json_metrics[key][k] = [float(x) for x in v]
                    else:
                        json_metrics[key][k] = v
            else:
                json_metrics[key] = value
        
        with open(metrics_file, 'w') as f:
            json.dump({'timestamp': datetime.now().isoformat(), 'metrics': json_metrics}, 
                     f, indent=2)
    
    def process_all_videos(self):
        """Process all videos in the video folder"""
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
        video_files = []
        
        for ext in video_extensions:
            video_files.extend(self.video_folder.glob(f'*{ext}'))
        
        if not video_files:
            print(f"No video files found in {self.video_folder}")
            return
        
        print(f"Found {len(video_files)} video(s) to process")
        
        for video_file in video_files:
            self.process_video(video_file)
        
        # Generate comparison report
        if len(self.all_video_metrics) > 1:
            self._generate_comparison_report()
        
        
        print(f"\n{'='*60}")
        print("All videos processed successfully!")
        print(f"Results saved in: {self.output_folder}")
        print(f"{'='*60}")
    
    def _generate_comparison_report(self):
        """Generate comparison plots across all videos"""
        fig, axes = plt.subplots(3, 3, figsize=(18, 15))
        fig.suptitle('Multi-Video Performance Comparison', fontsize=16, fontweight='bold')
        
        video_names = [Path(m['video_name']).stem for m in self.all_video_metrics]
        x_pos = np.arange(len(video_names))
        
        # 1. Precision Comparison
        ax1 = axes[0, 0]
        precisions = [m['metrics_at_0.5']['precision'] for m in self.all_video_metrics]
        bars1 = ax1.bar(x_pos, precisions, color='steelblue', edgecolor='black')
        ax1.set_ylabel('Precision')
        ax1.set_title('Precision @ 0.5 Threshold')
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(video_names, rotation=45, ha='right')
        ax1.set_ylim([0, 1])
        ax1.grid(True, alpha=0.3, axis='y')
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        # 2. Recall Comparison
        ax2 = axes[0, 1]
        recalls = [m['metrics_at_0.5']['recall'] for m in self.all_video_metrics]
        bars2 = ax2.bar(x_pos, recalls, color='green', edgecolor='black')
        ax2.set_ylabel('Recall')
        ax2.set_title('Recall @ 0.5 Threshold')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(video_names, rotation=45, ha='right')
        ax2.set_ylim([0, 1])
        ax2.grid(True, alpha=0.3, axis='y')
        for bar in bars2:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        # 3. F1-Score Comparison
        ax3 = axes[0, 2]
        f1_scores = [m['metrics_at_0.5']['f1_score'] for m in self.all_video_metrics]
        bars3 = ax3.bar(x_pos, f1_scores, color='coral', edgecolor='black')
        ax3.set_ylabel('F1-Score')
        ax3.set_title('F1-Score @ 0.5 Threshold')
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(video_names, rotation=45, ha='right')
        ax3.set_ylim([0, 1])
        ax3.grid(True, alpha=0.3, axis='y')
        for bar in bars3:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        # 4. mAP Comparison
        ax4 = axes[1, 0]
        maps = [m['mAP'] for m in self.all_video_metrics]
        bars4 = ax4.bar(x_pos, maps, color='purple', edgecolor='black')
        ax4.set_ylabel('mAP')
        ax4.set_title('Mean Average Precision')
        ax4.set_xticks(x_pos)
        ax4.set_xticklabels(video_names, rotation=45, ha='right')
        ax4.set_ylim([0, 1])
        ax4.grid(True, alpha=0.3, axis='y')
        for bar in bars4:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        # 5. Average Detections
        ax5 = axes[1, 1]
        avg_dets = [m['detection_statistics']['mean_detections'] for m in self.all_video_metrics]
        bars5 = ax5.bar(x_pos, avg_dets, color='teal', edgecolor='black')
        ax5.set_ylabel('Avg Detections per Frame')
        ax5.set_title('Average Player Detections')
        ax5.set_xticks(x_pos)
        ax5.set_xticklabels(video_names, rotation=45, ha='right')
        ax5.grid(True, alpha=0.3, axis='y')
        for bar in bars5:
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}', ha='center', va='bottom', fontsize=9)
        
        # 6. Average Poses
        ax6 = axes[1, 2]
        avg_poses = [m['pose_statistics']['mean_poses'] for m in self.all_video_metrics]
        bars6 = ax6.bar(x_pos, avg_poses, color='orange', edgecolor='black')
        ax6.set_ylabel('Avg Poses per Frame')
        ax6.set_title('Average Pose Detections')
        ax6.set_xticks(x_pos)
        ax6.set_xticklabels(video_names, rotation=45, ha='right')
        ax6.grid(True, alpha=0.3, axis='y')
        for bar in bars6:
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}', ha='center', va='bottom', fontsize=9)
        
        # 7. FPS Performance
        ax7 = axes[2, 0]
        fps_values = [m['performance']['avg_fps'] for m in self.all_video_metrics]
        bars7 = ax7.bar(x_pos, fps_values, color='crimson', edgecolor='black')
        ax7.set_ylabel('FPS')
        ax7.set_title('Average Processing Speed')
        ax7.set_xticks(x_pos)
        ax7.set_xticklabels(video_names, rotation=45, ha='right')
        ax7.grid(True, alpha=0.3, axis='y')
        for bar in bars7:
            height = bar.get_height()
            ax7.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}', ha='center', va='bottom', fontsize=9)
        
        # 8. Combined Metrics Radar Chart
        ax8 = axes[2, 1]
        categories = ['Precision', 'Recall', 'F1-Score', 'mAP']
        for idx, metrics in enumerate(self.all_video_metrics):
            values = [
                metrics['metrics_at_0.5']['precision'],
                metrics['metrics_at_0.5']['recall'],
                metrics['metrics_at_0.5']['f1_score'],
                metrics['mAP']
            ]
            angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
            values += values[:1]
            angles += angles[:1]
            
            ax8.plot(angles, values, 'o-', linewidth=2, label=video_names[idx])
            ax8.fill(angles, values, alpha=0.15)
        
        ax8.set_xticks(angles[:-1])
        ax8.set_xticklabels(categories)
        ax8.set_ylim([0, 1])
        ax8.set_title('Metrics Comparison (Radar)')
        ax8.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax8.grid(True)
        
        # 9. Overall Performance Heatmap
        ax9 = axes[2, 2]
        heatmap_data = []
        for metrics in self.all_video_metrics:
            heatmap_data.append([
                metrics['metrics_at_0.5']['precision'],
                metrics['metrics_at_0.5']['recall'],
                metrics['metrics_at_0.5']['f1_score'],
                metrics['mAP']
            ])
        
        im = ax9.imshow(heatmap_data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
        ax9.set_xticks(np.arange(len(categories)))
        ax9.set_yticks(np.arange(len(video_names)))
        ax9.set_xticklabels(categories)
        ax9.set_yticklabels(video_names)
        ax9.set_title('Performance Heatmap')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax9)
        cbar.set_label('Score', rotation=270, labelpad=15)
        
        # Add text annotations
        for i in range(len(video_names)):
            for j in range(len(categories)):
                text = ax9.text(j, i, f'{heatmap_data[i][j]:.3f}',
                              ha="center", va="center", color="black", fontsize=9)
        
        plt.tight_layout()
        plt.savefig(self.output_folder / 'graphs' / 'comparison_report.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Comparison report saved: comparison_report.png")


def main():
    """Main execution function"""
    print("\n" + "="*80)
    print("SPORTS PLAYER TRACKING SYSTEM - COMPLETE EVALUATION")
    print("="*80 + "\n")
    
    # Initialize tracker
    tracker = SportsPlayerTracker(
        video_folder='dataset',
        output_folder='output_new'
    )
    
    # Process all videos
    tracker.process_all_videos()


if __name__ == "__main__":
    main()