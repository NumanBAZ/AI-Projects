import pandas as pd 

data=pd.read_csv("movie.csv")

movie=data.loc[:,["movieId","title"]]

rating=pd.read_csv("rating.csv")
rating=rating.loc[:,["userId","movieId","rating"]]

data=pd.merge(movie,rating)


data=data.loc[:100000,:]

pivot_table=data.pivot_table(index=["userId"],columns=["title"],values="rating")

mov=pivot_table["Toy Story (1995)"]


sim_other_movie=pivot_table.corrwith(mov)
a=sim_other_movie.sort_values(ascending=False)