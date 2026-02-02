import pandas as pd
import numpy as np

class PopularityRecommender:
    def __init__(self, ratings_df, books_df):

        self.ratings_df = ratings_df
        self.books_df = books_df
        self.popular_books = None
        
    def fit(self, min_ratings=50):

        # Подсчитываем количество оценок и средний рейтинг для каждой книги
        book_stats = self.ratings_df.groupby('book_id').agg({
            'rating': ['count', 'mean']
        }).round(2)
        
        # Преобразуем многоуровневые индексы
        book_stats.columns = ['rating_count', 'avg_rating']
        book_stats = book_stats.reset_index()
        
        # Фильтруем книги по минимальному количеству оценок
        self.popular_books = book_stats[book_stats['rating_count'] >= min_ratings]

        self.popular_books = self.popular_books.sort_values('avg_rating', ascending=False)
        
        # Объединяем с информацией о книгах
        self.popular_books = self.popular_books.merge(
            self.books_df[['book_id', 'title', 'authors']], 
            on='book_id'
        )
        
        return self
    
    def get_top_books(self, n=10):
        
        #топ-N популярных книг 
       
        if self.popular_books is None:
            raise ValueError("Модель не обучена. Сначала вызовите fit()")
            
        return self.popular_books.head(n)
    
    def get_recommendations(self, n=10):
        return self.get_top_books(n)
