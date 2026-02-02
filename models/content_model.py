import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class ContentBasedRecommender:
    def __init__(self, books_df, book_tags_df, tags_df):
        """
        Инициализация контентной рекомендательной системы
        """
        self.books_df = books_df
        self.book_tags_df = book_tags_df
        self.tags_df = tags_df
        self.book_profiles = None
        self.tfidf_matrix = None
        self.cosine_sim = None
        self.tfidf = None
        
    def create_book_profiles(self):
        
        # Объединяем теги с их названиями
        book_tags_named = self.book_tags_df.merge(self.tags_df, on='tag_id')
        
        # Группируем теги по книгам
        book_tags_grouped = book_tags_named.groupby('goodreads_book_id')['tag_name'].apply(
            lambda x: ' '.join(x.astype(str))
        ).reset_index()
        
        # Создаем профили книг (название + теги)
        self.book_profiles = self.books_df[['book_id', 'goodreads_book_id', 'original_title']].copy()
        
        # Объединяем с тегами
        self.book_profiles = self.book_profiles.merge(book_tags_grouped, on='goodreads_book_id', how='left')
        
        # Создаем текстовый профиль
        self.book_profiles['profile'] = (
            self.book_profiles['original_title'].fillna('').astype(str) + ' ' + 
            self.book_profiles['tag_name'].fillna('')
        )
        
        return self
    
    def fit_tfidf(self, max_features=10000):

        if self.book_profiles is None:
            self.create_book_profiles()
            
        # Создаем TF-IDF векторизатор
        self.tfidf = TfidfVectorizer(stop_words='english', max_features=max_features, lowercase=True)
        self.tfidf_matrix = self.tfidf.fit_transform(self.book_profiles['profile'])
        
        # Вычисляем матрицу косинусного сходства
        self.cosine_sim = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)
        
        return self
    
    def get_similar_books(self, book_id, n=5):
        
        # Проверяем, что модель обучена
        if self.cosine_sim is None:
            raise ValueError("Модель не обучена. Сначала вызовите fit_tfidf()")
        
        # Находим индекс книги
        book_idx = self.book_profiles[self.book_profiles['book_id'] == book_id].index
        if len(book_idx) == 0:
            raise ValueError(f"Книга с ID {book_id} не найдена")
        
        book_idx = book_idx[0]
        
        # Получаем оценки сходства для всех книг
        sim_scores = list(enumerate(self.cosine_sim[book_idx]))
        
        # Сортируем по убыванию сходства
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Берем топ-N+1 (включая саму книгу)
        sim_scores = sim_scores[:n+1]
        
        # Исключаем саму книгу (первый элемент)
        sim_scores = sim_scores[1:]
        
        # Получаем индексы похожих книг
        book_indices = [i[0] for i in sim_scores]
        
        # Получаем информацию о похожих книгах
        similar_books = self.book_profiles.iloc[book_indices][['book_id']].copy()
        similar_books['similarity'] = [i[1] for i in sim_scores]
        
        # Объединяем с информацией о книгах
        result = similar_books.merge(self.books_df[['book_id', 'original_title', 'authors']], on='book_id')
        
        return result
    
    def get_book_title(self, book_id):
        #Возвращение названия книги по ID
        book_row = self.books_df[self.books_df['book_id'] == book_id]
        if len(book_row) > 0:
            return book_row['original_title'].iloc[0]
        return None
