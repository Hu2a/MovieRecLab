import { useEffect, useState } from 'react';
import { genreLabel } from './Visuals';
import type { Movie } from '../api/client';
export function MovieCard({ movie, onOpen }: { movie: Movie; onOpen: (id: number) => void }) {
  const [failed, setFailed] = useState(false);
  useEffect(() => setFailed(false), [movie.movie_id, movie.poster_url]);
  return <button className="movie-card" onClick={() => onOpen(movie.movie_id)}>
    <div className="poster" aria-hidden="true">{movie.poster_url && !failed ? <img className="poster-image" loading="lazy" src={movie.poster_url} onError={() => setFailed(true)} alt=""/> : <><span className="film-mark">M<span>R</span>L</span>
      <span className="poster-type">{movie.genres[0] ?? 'CINEMA'}</span>
      <span className="poster-year">{movie.year ?? '—'}</span><small>海报暂缺 · 本地占位</small></>}</div>
    <div className="movie-info"><h3>{movie.display_title || movie.title}</h3><p>{movie.genres.slice(0, 2).map(genreLabel).join(' / ')}</p><span className="movie-year">{movie.year??'年份未知'}</span><span className="movie-open">查看电影 ↗</span></div>
  </button>;
}
