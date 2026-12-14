import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { Home } from './pages/Home';
import { Admin } from './pages/Admin';
import './style.css';

createRoot(document.getElementById('root')!).render(<StrictMode>{window.location.pathname.startsWith('/admin') ? <Admin /> : <Home />}</StrictMode>);

