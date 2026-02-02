import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
import warnings
warnings.filterwarnings('ignore')

class ItemBasedCollaborativeFiltering:
    def __init__(self, ratings_df):

        self.ratings_df = ratings_df
        self.user_item_matrix = None
        self.item_similarity_matrix = None
        self.users_map = None
        self.items_map = None
        self.users_map_inv = None
        self.items_map_inv = None
        
    def create_user_item_matrix(self, implicit_feedback=False, threshold=4):
    
        # Создаем матрицу пользователь-товар

        if implicit_feedback:
            # Создаем бинарные оценки
            ratings_processed = self.ratings_df.copy()
            ratings_processed['rating'] = (ratings_processed['rating'] >= threshold).astype(int)
        else:
            ratings_processed = self.ratings_df.copy()

        self.user_item_matrix = ratings_processed.pivot_table(
            index='user_id', 
            columns='book_id', 
            values='rating', 
            fill_value=0
        )
        
        # маппинги для быстрого доступа
        self.users_map = {user: idx for idx, user in enumerate(self.user_item_matrix.index)}
        self.items_map = {item: idx for idx, item in enumerate(self.user_item_matrix.columns)}
        self.users_map_inv = {idx: user for user, idx in self.users_map.items()}
        self.items_map_inv = {idx: item for item, idx in self.items_map.items()}
        
        return self
    
    def compute_item_similarity(self, method='cosine'):

        # Матрица схожести между товарами

        if self.user_item_matrix is None:
            raise ValueError("Матрица пользователь-товар не создана. Сначала вызовите create_user_item_matrix()")
        
        # Преобразуем в разреженную матрицу для эффективности
        sparse_matrix = csr_matrix(self.user_item_matrix.values)
        
        if method == 'cosine':
            # Вычисляем косинусную схожесть
            self.item_similarity_matrix = cosine_similarity(sparse_matrix.T)
        elif method == 'pearson':
            # Вычисляем корреляцию Пирсона
            corr_matrix = np.corrcoef(sparse_matrix.T.toarray())
            # Заменяем NaN на 0
            corr_matrix = np.nan_to_num(corr_matrix)
            self.item_similarity_matrix = corr_matrix
        else:
            raise ValueError("Метод должен быть 'cosine' или 'pearson'")
        
        return self
    
    def predict_rating(self, user_id, book_id, k=50):
        
        if self.item_similarity_matrix is None:
            raise ValueError("Матрица схожести не вычислена. Сначала вызовите compute_item_similarity()")
        
        # Проверяем существование пользователя и книги
        if user_id not in self.users_map:
            # Новый пользователь - возвращаем средний рейтинг книги
            book_ratings = self.ratings_df[self.ratings_df['book_id'] == book_id]['rating']
            if len(book_ratings) > 0:
                return book_ratings.mean()
            else:
                return self.ratings_df['rating'].mean()
        
        if book_id not in self.items_map:
            # Новая книга - возвращаем средний рейтинг пользователя
            user_ratings = self.ratings_df[self.ratings_df['user_id'] == user_id]['rating']
            if len(user_ratings) > 0:
                return user_ratings.mean()
            else:
                return self.ratings_df['rating'].mean()
        
        # Получаем индексы пользователя и книги
        user_idx = self.users_map[user_id]
        book_idx = self.items_map[book_id]
        
        # Получаем оценки пользователя
        user_ratings = self.user_item_matrix.iloc[user_idx].values
        
        # Получаем схожесть книги с другими книгами
        similarities = self.item_similarity_matrix[book_idx]
        
        # Находим книги, которые пользователь оценил
        rated_items = np.where(user_ratings > 0)[0]
        
        if len(rated_items) == 0:
            # Пользователь не оценил ни одной книги
            return self.ratings_df[self.ratings_df['book_id'] == book_id]['rating'].mean()
        
        # Получаем схожести для оцененных пользователем книг
        relevant_similarities = similarities[rated_items]
        user_item_ratings = user_ratings[rated_items]
        
        # Сортируем по убыванию схожести и берем топ-k
        sorted_indices = np.argsort(relevant_similarities)[::-1][:k]
        
        if len(sorted_indices) == 0 or np.sum(np.abs(relevant_similarities[sorted_indices])) == 0:
            # Нет похожих книг или нулевая схожесть
            return np.mean(user_item_ratings)
        
        # Вычисляем предсказание как взвешенное среднее
        top_similarities = relevant_similarities[sorted_indices]
        top_ratings = user_item_ratings[sorted_indices]
        
        # Избегаем деления на ноль
        similarity_sum = np.sum(np.abs(top_similarities))
        if similarity_sum == 0:
            return np.mean(top_ratings)
        
        prediction = np.sum(top_similarities * top_ratings) / similarity_sum
        
        return prediction
    
    def get_recommendations(self, user_id, n=5, exclude_rated=True):
        """
        Возвращает топ-N рекомендаций для пользователя
        """
        if self.item_similarity_matrix is None:
            raise ValueError("Матрица схожести не вычислена. Сначала вызовите compute_item_similarity()")
        

        if user_id not in self.users_map:
            return pd.DataFrame(columns=['book_id', 'predicted_rating'])

        user_idx = self.users_map[user_id]
        user_ratings = self.user_item_matrix.iloc[user_idx].values
        
        # Находим неоцененные книги
        if exclude_rated:
            unrated_items = np.where(user_ratings == 0)[0]
        else:
            unrated_items = np.arange(len(user_ratings))
  
        predictions = []
        for item_idx in unrated_items:
            book_id = self.items_map_inv[item_idx]
            predicted_rating = self.predict_rating(user_id, book_id)
            predictions.append((book_id, predicted_rating))
        
        # Сортируем по убыванию предсказанных оценок
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        # Берем топ-N
        top_predictions = predictions[:n]

        result_df = pd.DataFrame(top_predictions, columns=['book_id', 'predicted_rating'])
        
        return result_df
