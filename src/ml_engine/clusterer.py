"""Spatio-Temporal-Semantic Event Clusterer.

Combines semantic embeddings, great-circle Haversine distance, and temporal
deltas into a composite metric to consolidate raw reports into event clusters.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.cluster import DBSCAN

from src.config import settings, FusionWeights
from src.ingestion.ais_correlator import compute_temporal_delta_hours, haversine_distance_km
from src.ingestion.models import CorrelatedEventTrack, EnrichedOSINTEvent
from src.ml_engine.embedder import SemanticEmbedder
from src.ml_engine.models import EventCluster

logger = logging.getLogger(__name__)

R_MAX_KM = 1500.0  # Max geographic bounding radius in km
T_MAX_HOURS = 72.0  # Max temporal window in hours


class SpatioTemporalClusterer:
    """Consolidates OSINT events using a composite Spatio-Temporal-Semantic distance metric."""

    def __init__(
        self,
        weights: Optional[FusionWeights] = None,
        eps: float = 0.44,
        embedder: Optional[SemanticEmbedder] = None,
    ):
        self.weights = weights or settings.fusion_weights
        self.weights.validate()
        self.eps = eps
        self.embedder = embedder or SemanticEmbedder()

    def compute_composite_distance_matrix(
        self, events: List[EnrichedOSINTEvent]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute the NxN composite distance matrix D(i, j).

        D(i, j) = alpha * D_sem(i, j) + beta * (D_hav(i, j) / R_max) + gamma * (Delta_t(i, j) / T_max)
        with a hard semantic gate preventing unrelated stories at the same location from merging.
        """
        n = len(events)
        if n == 0:
            return np.empty((0, 0), dtype=np.float32), np.empty((0, 128), dtype=np.float32)

        # 1. Pure semantic embeddings (avoid padding with region name, which falsely merges co-located topics)
        texts = [
            f"{e.title} {' '.join(e.keywords_matched)}"
            for e in events
        ]
        embeddings = self.embedder.embed_texts(texts)

        # Pairwise cosine distance: D_sem = 1 - (e_i . e_j)
        cosine_sim = np.dot(embeddings, embeddings.T)
        cosine_dist = np.clip(1.0 - cosine_sim, 0.0, 2.0)

        # 2. Spatial distance matrix (Haversine normalized by R_max)
        spatial_dist = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            for j in range(i + 1, n):
                d_km = haversine_distance_km(
                    events[i].latitude, events[i].longitude,
                    events[j].latitude, events[j].longitude,
                )
                norm_d = min(1.0, d_km / R_MAX_KM)
                spatial_dist[i, j] = norm_d
                spatial_dist[j, i] = norm_d

        # 3. Temporal distance matrix (Hours delta normalized by T_max)
        temporal_dist = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            for j in range(i + 1, n):
                dt_hours = compute_temporal_delta_hours(
                    events[i].timestamp_utc, events[j].timestamp_utc
                )
                norm_dt = min(1.0, dt_hours / T_MAX_HOURS)
                temporal_dist[i, j] = norm_dt
                temporal_dist[j, i] = norm_dt

        # 4. Composite matrix with hard semantic gate (cosine_sim < 0.35 never merges)
        composite_dist = (
            self.weights.alpha_semantic * cosine_dist
            + self.weights.beta_spatial * spatial_dist
            + self.weights.gamma_temporal * temporal_dist
        )
        composite_dist = np.where(cosine_dist > 0.65, 1.0, composite_dist)

        # Guarantee zero diagonal
        np.fill_diagonal(composite_dist, 0.0)
        return composite_dist, embeddings

    def cluster_events(
        self,
        events: List[EnrichedOSINTEvent],
        correlated_tracks_map: Optional[Dict[str, List[CorrelatedEventTrack]]] = None,
    ) -> List[EventCluster]:
        """Cluster a list of events into consolidated EventCluster objects.

        Args:
            events: List of EnrichedOSINTEvent instances.
            correlated_tracks_map: Optional mapping of event_id -> List of CorrelatedEventTrack.

        Returns:
            List of EventCluster instances.
        """
        if not events:
            return []

        correlated_tracks_map = correlated_tracks_map or {}
        dist_matrix, embeddings = self.compute_composite_distance_matrix(events)

        # Run DBSCAN with precomputed metric
        dbscan = DBSCAN(eps=self.eps, min_samples=1, metric="precomputed")
        cluster_labels = dbscan.fit_predict(dist_matrix)

        # Group events by assigned label
        clusters_dict: Dict[int, List[int]] = {}
        for idx, label in enumerate(cluster_labels):
            clusters_dict.setdefault(label, []).append(idx)

        consolidated_clusters: List[EventCluster] = []
        for cluster_idx, member_indices in enumerate(clusters_dict.values()):
            member_events = [events[i] for i in member_indices]
            cluster_id = f"INTEL_{cluster_idx+1:03d}"

            # Calculate centroid coordinates
            centroid_lat = float(np.mean([e.latitude for e in member_events]))
            centroid_lon = float(np.mean([e.longitude for e in member_events]))

            # Find representative title (closest to semantic cluster centroid)
            member_embeddings = embeddings[member_indices]
            center_vec = np.mean(member_embeddings, axis=0, keepdims=True)
            center_norm = center_vec / (np.linalg.norm(center_vec) + 1e-6)
            sims = np.dot(member_embeddings, center_norm.T).flatten()
            best_idx = int(np.argmax(sims))
            representative_title = member_events[best_idx].title

            # Temporal range & duration
            timestamps = [
                datetime.fromisoformat(e.timestamp_utc.replace("Z", "+00:00"))
                for e in member_events
            ]
            earliest_dt = min(timestamps)
            latest_dt = max(timestamps)
            duration_hours = max(1.0, (latest_dt - earliest_dt).total_seconds() / 3600.0)

            # Domain diversity & Shannon entropy: H(S) = - sum(p * log2(p))
            domains = [e.domain for e in member_events]
            domain_counts = {}
            for d in domains:
                domain_counts[d] = domain_counts.get(d, 0) + 1

            n_articles = len(member_events)
            entropy = 0.0
            for count in domain_counts.values():
                p = count / n_articles
                entropy -= p * math.log2(p)

            num_unique_domains = len(domain_counts)
            max_possible_entropy = math.log2(num_unique_domains) if num_unique_domains > 1 else 1.0
            diversity_ratio = entropy / max_possible_entropy if max_possible_entropy > 0 else 1.0

            # Conflict & Sentiment metrics
            avg_goldstein = float(np.mean([e.goldstein_scale for e in member_events]))
            avg_tone = float(np.mean([e.tone_polarity for e in member_events]))
            article_velocity = n_articles / duration_hours

            # Aggregate correlated vessel tracks
            cluster_tracks: List[CorrelatedEventTrack] = []
            seen_track_keys = set()
            for e in member_events:
                for trk in correlated_tracks_map.get(e.event_id, []):
                    key = (trk.mmsi, trk.correlation_type)
                    if key not in seen_track_keys:
                        seen_track_keys.add(key)
                        cluster_tracks.append(trk)

            # Global Region & Intelligence Domain (majority vote)
            sectors = [e.sector for e in member_events]
            primary_sector = max(set(sectors), key=sectors.count)
            domains_cat = [getattr(e, "domain_category", "GEOPOLITICS") for e in member_events]
            primary_domain_cat = max(set(domains_cat), key=domains_cat.count)
            locations = [getattr(e, "location_name", "Global") for e in member_events]
            primary_location = max(set(locations), key=locations.count)
            raw_urls = [e.url for e in member_events if e.url]

            consolidated_clusters.append(
                EventCluster(
                    cluster_id=cluster_id,
                    member_event_ids=[e.event_id for e in member_events],
                    representative_title=representative_title,
                    centroid_lat=round(centroid_lat, 4),
                    centroid_lon=round(centroid_lon, 4),
                    sector=primary_sector,
                    earliest_timestamp_utc=earliest_dt.isoformat(),
                    latest_timestamp_utc=latest_dt.isoformat(),
                    time_window_hours=round(duration_hours, 2),
                    article_count=n_articles,
                    source_domains=list(domain_counts.keys()),
                    source_diversity_entropy=round(entropy, 3),
                    source_diversity_ratio=round(diversity_ratio, 3),
                    avg_goldstein=round(avg_goldstein, 2),
                    avg_tone=round(avg_tone, 2),
                    article_velocity_per_hour=round(article_velocity, 3),
                    correlated_vessel_tracks=cluster_tracks,
                    member_events=member_events,
                    domain_category=primary_domain_cat,
                    location_name=primary_location,
                    raw_urls=raw_urls,
                )
            )

        # Sort clusters by article count descending
        consolidated_clusters.sort(key=lambda c: c.article_count, reverse=True)
        logger.info(
            f"Clustering complete: Consolidated {len(events)} events into {len(consolidated_clusters)} clusters."
        )
        return consolidated_clusters
