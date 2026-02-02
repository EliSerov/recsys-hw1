import argparse
import os
import json
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Локальные модели
from models.popularity_model import PopularityRecommender
from models.content_model import ContentBasedRecommender
from models.item_based_cf import ItemBasedCollaborativeFiltering
from models.svd_model import SurpriseSVDRecommender


class RecommenderPipeline:
    def __init__(self, data_dir: str = "data", output_dir: str = "output"):
        
        # Инициализация пайплайна
        
        self.data_dir = data_dir
        self.output_dir = output_dir
        
        # Данные
        self.ratings: Optional[pd.DataFrame] = None
        self.books: Optional[pd.DataFrame] = None
        self.tags: Optional[pd.DataFrame] = None
        self.book_tags: Optional[pd.DataFrame] = None
        
        # Train/test split
        self.train_ratings: Optional[pd.DataFrame] = None
        self.test_ratings: Optional[pd.DataFrame] = None
        
        # Модели
        self.models: Dict = {}
        
        # Метрики
        self.metrics: Dict = {}
        
        # Создаем директорию для результатов
        os.makedirs(output_dir, exist_ok=True)
    

    # ЭТАП 1: Загружаем данные

    def load_data(self) -> "RecommenderPipeline":

        print("ТАП 1: Загружаем данные")

        start_time = time.time()
        
        # Загружаем файлы
        self.ratings = pd.read_csv(os.path.join(self.data_dir, "ratings.csv"))
        self.books = pd.read_csv(os.path.join(self.data_dir, "books.csv"))
        self.tags = pd.read_csv(os.path.join(self.data_dir, "tags.csv"))
        self.book_tags = pd.read_csv(os.path.join(self.data_dir, "book_tags.csv"))
        
        elapsed = time.time() - start_time
        
        print(f"✓ Загружено за {elapsed:.2f} сек")
        print(f"  - Ratings: {self.ratings.shape[0]:,} записей")
        print(f"  - Books: {self.books.shape[0]:,} книг")
        print(f"  - Tags: {self.tags.shape[0]:,} тегов")
        print(f"  - Book_tags: {self.book_tags.shape[0]:,} связей")
        
        return self

    # ЭТАП 2: Предобработка
    
    def preprocess(self, test_size: float = 0.2, min_user_ratings: int = 5) -> "RecommenderPipeline":
        
        #очистка и разделение на train/test.

        print("ЭТАП 2: Предобработка")

        start_time = time.time()
        initial_count = len(self.ratings)
        
        # Удаляем оценки для несуществующих книг
        valid_books = set(self.books["book_id"])
        self.ratings = self.ratings[self.ratings["book_id"].isin(valid_books)]
        print(f"✓ Удалено оценок для несуществующих книг: {initial_count - len(self.ratings):,}")
        
        # Удаляем дубликаты
        before_dedup = len(self.ratings)
        self.ratings = self.ratings.drop_duplicates(subset=["user_id", "book_id"])
        print(f"✓ Удалено дубликатов: {before_dedup - len(self.ratings):,}")
        
        # Фильтруем пользователей с малым количеством оценок
        user_counts = self.ratings.groupby("user_id").size()
        valid_users = user_counts[user_counts >= min_user_ratings].index
        before_filter = len(self.ratings)
        self.ratings = self.ratings[self.ratings["user_id"].isin(valid_users)]
        print(f"✓ Удалено оценок малоактивных пользователей: {before_filter - len(self.ratings):,}")
        
        # Разделяем на train/test
        self.train_ratings, self.test_ratings = train_test_split(
            self.ratings, test_size=test_size, random_state=42
        )
        
        elapsed = time.time() - start_time
        
        print(f"\n✓ Предобработка завершена за {elapsed:.2f} сек")
        print(f"  - Train: {len(self.train_ratings):,} оценок")
        print(f"  - Test: {len(self.test_ratings):,} оценок")
        print(f"  - Уникальных пользователей: {self.ratings['user_id'].nunique():,}")
        print(f"  - Уникальных книг: {self.ratings['book_id'].nunique():,}")
        
        return self
    
    # ЭТАП 3: Обучение моделей
    
    def train_models(self, 
                     train_popularity: bool = True,
                     train_content: bool = True,
                     train_cf: bool = True,
                     train_svd: bool = True) -> "RecommenderPipeline":

        print("ЭТАП 3: Обучение моделей")

        total_start = time.time()
        
        # 3.1 Popularity Model
        if train_popularity:
            print("\n[1/4] Обучение Popularity Model...")
            start = time.time()
            self.models["popularity"] = PopularityRecommender(self.train_ratings, self.books)
            self.models["popularity"].fit(min_ratings=30)
            print(f"      ✓ Готово за {time.time() - start:.2f} сек")
        
        # 3.2 Content-Based Model
        if train_content:
            print("\n[2/4] Обучение Content-Based Model...")
            start = time.time()
            self.models["content"] = ContentBasedRecommender(self.books, self.book_tags, self.tags)
            self.models["content"].create_book_profiles().fit_tfidf(max_features=10000)
            print(f"      ✓ Готово за {time.time() - start:.2f} сек")
        
        # 3.3 Item-Based CF
        if train_cf:
            print("\n[3/4] Обучение Item-Based CF...")
            start = time.time()
            self.models["item_cf"] = ItemBasedCollaborativeFiltering(self.train_ratings)
            self.models["item_cf"].create_user_item_matrix(implicit_feedback=False)
            self.models["item_cf"].compute_item_similarity(method="cosine")
            print(f"      ✓ Готово за {time.time() - start:.2f} сек")
        
        # 3.4 SVD Model
        if train_svd:
            print("\n[4/4] Обучение SVD Model...")
            start = time.time()
            self.models["svd"] = SurpriseSVDRecommender(self.train_ratings)
            self.models["svd"].prepare_data(test_size=0.1)
            self.models["svd"].fit(n_factors=50, n_epochs=10)
            print(f"      ✓ Готово за {time.time() - start:.2f} сек")
        
        total_elapsed = time.time() - total_start
        print(f"\n✓ Все модели обучены за {total_elapsed:.2f} сек")
        
        return self
    
 
    # ЭТАП 4: Генерация рекомендаций
    
    def get_recommendations(self, 
                            user_id: int, 
                            n: int = 10,
                            model_name: str = "hybrid") -> pd.DataFrame:

        if model_name == "hybrid":
            return self._get_hybrid_recommendations(user_id, n)
        
        if model_name not in self.models:
            raise ValueError(f"Модель '{model_name}' не обучена")
        
        model = self.models[model_name]
        
        if model_name == "popularity":
            recs = model.get_top_books(n)
            return recs[["book_id", "title", "avg_rating"]].rename(columns={"avg_rating": "score"})
        
        elif model_name == "content":
            # Берем случайную книгу из истории пользователя
            user_books = self.train_ratings[self.train_ratings["user_id"] == user_id]
            if len(user_books) == 0:
                return self.get_recommendations(user_id, n, "popularity")
            seed_book = user_books.sample(1, random_state=42)["book_id"].iloc[0]
            recs = model.get_similar_books(seed_book, n=n)
            return recs[["book_id", "original_title", "similarity"]].rename(
                columns={"original_title": "title", "similarity": "score"}
            )
        
        elif model_name == "item_cf":
            recs = model.get_recommendations(user_id, n=n)
            if recs.empty:
                return self.get_recommendations(user_id, n, "popularity")
            recs = recs.merge(self.books[["book_id", "title"]], on="book_id", how="left")
            return recs[["book_id", "title", "predicted_rating"]].rename(
                columns={"predicted_rating": "score"}
            )
        
        elif model_name == "svd":
            recs = model.get_recommendations(user_id, n=n)
            if recs.empty:
                return self.get_recommendations(user_id, n, "popularity")
            recs = recs.merge(self.books[["book_id", "title"]], on="book_id", how="left")
            return recs[["book_id", "title", "predicted_rating"]].rename(
                columns={"predicted_rating": "score"}
            )
        
        raise ValueError(f"Неизвестная модель: {model_name}")
    
    def _get_hybrid_recommendations(self, user_id: int, n: int = 10) -> pd.DataFrame:
        
        user_history = self.train_ratings[self.train_ratings["user_id"] == user_id]
        is_cold_user = len(user_history) < 10
        
        candidates = {}
        
        # 1. Content-based — ОСНОВНОЙ источник (вес 0.6)
        
        if "content" in self.models and len(user_history) > 0:
            # Берём до 5 книг с высокими оценками как seeds
            high_rated = user_history[user_history["rating"] >= 4]
            if len(high_rated) == 0:
                high_rated = user_history
            seed_books = high_rated.sample(min(5, len(high_rated)), random_state=42)["book_id"].tolist()
            
            for seed_book in seed_books:
                try:
                    content_recs = self.models["content"].get_similar_books(seed_book, n=n)
                    for _, row in content_recs.iterrows():
                        bid = row["book_id"]
                        # Основной вес для content
                        candidates[bid] = candidates.get(bid, 0) + row["similarity"] * 0.6 / len(seed_books)
                except:
                    continue
        
        # 2. Item-CF — вес 0.3 для активных
        if not is_cold_user and "item_cf" in self.models:
            try:
                cf_recs = self.models["item_cf"].get_recommendations(user_id, n=n * 2)
                for _, row in cf_recs.iterrows():
                    bid = row["book_id"]
                    # Нормализуем рейтинг в [0,1] и применяем вес
                    score = (row["predicted_rating"] - 1) / 4  # [1,5] -> [0,1]
                    candidates[bid] = candidates.get(bid, 0) + score * 0.3
            except:
                pass
        
        # 3. Popularity — только для cold start(вес 0.1)
        if "popularity" in self.models:
            pop_recs = self.models["popularity"].get_top_books(n)
            for _, row in pop_recs.iterrows():
                bid = row["book_id"]
                score = (row["avg_rating"] - 1) / 4  # [1,5] -> [0,1]
                weight = 0.3 if is_cold_user else 0.1
                candidates[bid] = candidates.get(bid, 0) + score * weight
        
        # SVD не включаем — показал худшие результаты на этом датасете
        
        # Исключаем уже прочитанные
        read_books = set(user_history["book_id"])
        candidates = {k: v for k, v in candidates.items() if k not in read_books}
        
        # Сортируем и берем топ-N
        sorted_candidates = sorted(candidates.items(), key=lambda x: x[1], reverse=True)[:n]
        
        result = pd.DataFrame(sorted_candidates, columns=["book_id", "score"])
        result = result.merge(self.books[["book_id", "title"]], on="book_id", how="left")
        
        return result[["book_id", "title", "score"]]

    # ЭТАП 5: Оценка качества
    def evaluate(self, k: int = 10, max_users: int = 100) -> Dict:

        print("ЭТАП 5: Оценка качества")
        
        # Собираем релевантные книги из теста (rating >= 4)
        relevant = self.test_ratings[self.test_ratings["rating"] >= 4]
        user_relevant = relevant.groupby("user_id")["book_id"].apply(set).to_dict()
        
        # Выбираем пользователей для оценки
        test_users = list(user_relevant.keys())[:max_users]
        
        results = {}
        model_names = list(self.models.keys()) + ["hybrid"]
        
        for model_name in model_names:
            print(f"\nОценка модели: {model_name}...")
            
            precisions, recalls, ndcgs = [], [], []
            
            for user_id in tqdm(test_users, desc=model_name):
                try:
                    recs = self.get_recommendations(user_id, n=k, model_name=model_name)
                    rec_ids = set(recs["book_id"].tolist())
                    rel_ids = user_relevant.get(user_id, set())
                    
                    if not rel_ids:
                        continue
                    
                    # Precision@K
                    hits = len(rec_ids & rel_ids)
                    precision = hits / k
                    precisions.append(precision)
                    
                    # Recall@K
                    recall = hits / len(rel_ids) if rel_ids else 0
                    recalls.append(recall)
                    
                    # nDCG@K
                    rec_list = recs["book_id"].tolist()
                    dcg = sum(1 / np.log2(i + 2) for i, bid in enumerate(rec_list) if bid in rel_ids)
                    idcg = sum(1 / np.log2(i + 2) for i in range(min(len(rel_ids), k)))
                    ndcg = dcg / idcg if idcg > 0 else 0
                    ndcgs.append(ndcg)
                    
                except Exception as e:
                    continue
            
            results[model_name] = {
                f"Precision@{k}": np.mean(precisions) if precisions else 0,
                f"Recall@{k}": np.mean(recalls) if recalls else 0,
                f"nDCG@{k}": np.mean(ndcgs) if ndcgs else 0,
            }
            
            print(f"  Precision@{k}: {results[model_name][f'Precision@{k}']:.4f}")
            print(f"  Recall@{k}: {results[model_name][f'Recall@{k}']:.4f}")
            print(f"  nDCG@{k}: {results[model_name][f'nDCG@{k}']:.4f}")
        
        self.metrics = results
        return results
    
    # сохранение результатов
    
    def save_results(self) -> None:
        #Сохранм метрики в JSON-файл
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(self.output_dir, f"metrics_{timestamp}.json")
        
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.metrics, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Метрики сохранены: {filepath}")
    
    def print_comparison_table(self) -> None:
        if not self.metrics:
            print("Нет метрик для отображения.")
            return

        df = pd.DataFrame(self.metrics).T
        print(df.to_string())
    
    # Запуск
    
    def run(self, evaluate: bool = True, k: int = 10, max_users: int = 100) -> "RecommenderPipeline":
        
        total_start = time.time()
        
        # 1. Загрузка
        self.load_data()
        
        # 2. Предобработка
        self.preprocess()
        
        # 3. Обучение
        self.train_models()
        
        # 4. Оценка 
        if evaluate:
            self.evaluate(k=k, max_users=max_users)
            self.print_comparison_table()
            self.save_results()
        
        total_elapsed = time.time() - total_start

        print(f"Пайплайн завершен за {total_elapsed:.1f} сек")
        
        return self


def main():
    parser = argparse.ArgumentParser(
        description="Сквозной пайплайн рекомендательной системы книг"
    )
    parser.add_argument(
        "--data_dir", type=str, default="data",
        help="Директория с CSV-файлами данных (default: data)"
    )
    parser.add_argument(
        "--output_dir", type=str, default="output",
        help="Директория для сохранения результатов (default: output)"
    )
    parser.add_argument(
        "--evaluate", action="store_true",
        help="Выполнить оценку качества моделей"
    )
    parser.add_argument(
        "--user_id", type=int, default=None,
        help="ID пользователя для демонстрации рекомендаций"
    )
    parser.add_argument(
        "--k", type=int, default=10,
        help="Количество рекомендаций (default: 10)"
    )
    parser.add_argument(
        "--max_users", type=int, default=100,
        help="Максимум пользователей для оценки (default: 100)"
    )
    
    args = parser.parse_args()
    
    # Создаём и запускаем пайплайн
    pipeline = RecommenderPipeline(data_dir=args.data_dir, output_dir=args.output_dir)
    pipeline.run(evaluate=args.evaluate, k=args.k, max_users=args.max_users)
    
    # Демонстрация рекомендаций для конкретного пользователя
    if args.user_id is not None:
        print(f"\nРекомендации для пользователя {args.user_id}\n")
        
        for model_name in ["popularity", "content", "item_cf", "svd", "hybrid"]:
            print(f"\n{model_name.upper()}")
            try:
                recs = pipeline.get_recommendations(args.user_id, n=args.k, model_name=model_name)
                print(recs.to_string(index=False))
            except Exception as e:
                print(f"Ошибка: {e}")


if __name__ == "__main__":
    main()
