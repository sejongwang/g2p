#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
g2p-en 레이턴시 벤치마크
p50, p95, p99 측정
"""

import time
import numpy as np
from g2p_en import G2p

# 테스트 문장들
test_cases = {
    "짧은 문장 (일반)": [
        "Hello world.",
        "How are you?",
        "Good morning.",
        "Thank you very much.",
        "I like cats and dogs.",
    ],
    "중간 문장 (일반 단어)": [
        "I have $250 in my pocket and need to buy some groceries.",
        "The quick brown fox jumps over the lazy dog every single day.",
        "Machine learning models require large amounts of training data.",
    ],
    "동형이의어 포함": [
        "I refuse to collect the refuse around here.",
        "The dove dove into the water.",
        "They were too close to the door to close it.",
    ],
    "OOV 많음 (신조어)": [
        "I'm an activationist and a sustainabilitarian.",
        "The cyberpunks are bitcoining in the metaverse.",
        "Entrepreneurship requires innovativeness and adaptability.",
    ],
    "긴 문장": [
        "The rapid advancement of artificial intelligence and machine learning technologies has revolutionized numerous industries, from healthcare to finance, enabling unprecedented levels of automation and data-driven decision making.",
    ]
}

def benchmark_latency(g2p, test_sentences, warmup=3, iterations=100):
    """레이턴시 측정"""
    latencies = []

    # Warmup
    for _ in range(warmup):
        for text in test_sentences:
            g2p(text)

    # 실제 측정
    for _ in range(iterations):
        for text in test_sentences:
            start = time.perf_counter()
            g2p(text)
            end = time.perf_counter()
            latencies.append((end - start) * 1000)  # ms로 변환

    return np.array(latencies)

def print_stats(latencies, category_name):
    """통계 출력"""
    print(f"\n{'='*60}")
    print(f"📊 {category_name}")
    print(f"{'='*60}")
    print(f"샘플 수: {len(latencies)}")
    print(f"평균:    {np.mean(latencies):8.2f} ms")
    print(f"중앙값:  {np.median(latencies):8.2f} ms")
    print(f"최소:    {np.min(latencies):8.2f} ms")
    print(f"최대:    {np.max(latencies):8.2f} ms")
    print(f"표준편차: {np.std(latencies):8.2f} ms")
    print(f"\n📈 백분위수:")
    print(f"p50:     {np.percentile(latencies, 50):8.2f} ms")
    print(f"p90:     {np.percentile(latencies, 90):8.2f} ms")
    print(f"p95:     {np.percentile(latencies, 95):8.2f} ms")
    print(f"p99:     {np.percentile(latencies, 99):8.2f} ms")

if __name__ == "__main__":
    print("🚀 g2p-en 레이턴시 벤치마크 시작...")
    print("G2p 모델 로딩 중...")

    # 초기화 시간 측정
    start_init = time.perf_counter()
    g2p = G2p()
    end_init = time.perf_counter()
    init_time = (end_init - start_init) * 1000

    print(f"✅ 초기화 완료: {init_time:.2f} ms\n")

    # 각 카테고리별 벤치마크
    all_latencies = []
    for category, sentences in test_cases.items():
        latencies = benchmark_latency(g2p, sentences, warmup=2, iterations=50)
        print_stats(latencies, category)
        all_latencies.extend(latencies)

    # 전체 통계
    print_stats(np.array(all_latencies), "🌟 전체 통합 결과")

    print(f"\n{'='*60}")
    print("✅ 벤치마크 완료!")
    print(f"{'='*60}\n")
