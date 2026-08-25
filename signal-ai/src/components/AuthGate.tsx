import React, { useCallback, useEffect, useState } from 'react';
import { LockKeyhole, LoaderCircle } from 'lucide-react';
import { apiFetch, setCsrfToken } from '../lib/api';

export interface AuthUser {
  username: string;
  role: 'viewer' | 'researcher' | 'operator' | 'admin' | 'service';
  auth_type: 'session' | 'api_token' | 'development';
}

interface AuthGateProps {
  children: (user: AuthUser, logout: () => Promise<void>) => React.ReactNode;
}

export const AuthGate: React.FC<AuthGateProps> = ({ children }) => {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [loading, setLoading] = useState(true);
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');
  const [submitting, setSubmitting] = useState(false);

  const refreshSession = useCallback(async () => {
    try {
      const response = await apiFetch('/api/auth/session');
      if (!response.ok) return;
      const session = await response.json();
      setCsrfToken(session.csrf_token || null);
      setUser(session.user);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshSession();
  }, [refreshSession]);

  const login = async (event: React.FormEvent) => {
    event.preventDefault();
    setSubmitting(true);
    setError('');
    try {
      const response = await apiFetch('/api/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username: username.trim(), password }),
      });
      if (!response.ok) {
        setError('ชื่อผู้ใช้หรือรหัสผ่านไม่ถูกต้อง');
        return;
      }
      const result = await response.json();
      setCsrfToken(result.csrf_token);
      setUser(result.user);
      setPassword('');
    } catch {
      setError('ไม่สามารถเชื่อมต่อระบบยืนยันตัวตนได้');
    } finally {
      setSubmitting(false);
    }
  };

  const logout = useCallback(async () => {
    await apiFetch('/api/auth/logout', { method: 'POST' });
    setCsrfToken(null);
    setUser(null);
  }, []);

  if (loading) {
    return (
      <div className="min-h-screen bg-[#070609] text-orange-300 flex items-center justify-center">
        <LoaderCircle className="w-7 h-7 animate-spin" aria-label="Loading session" />
      </div>
    );
  }

  if (user) return <>{children(user, logout)}</>;

  return (
    <main className="min-h-screen bg-[#070609] text-slate-100 flex items-center justify-center p-5">
      <div className="absolute inset-0 pointer-events-none bg-[radial-gradient(circle_at_top,rgba(249,115,22,0.20),transparent_45%)]" />
      <form onSubmit={login} className="relative w-full max-w-sm rounded-3xl border border-white/10 bg-[#15111b]/95 p-7 shadow-2xl backdrop-blur-xl">
        <div className="mb-6 flex items-center gap-3">
          <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-gradient-to-br from-orange-600 to-amber-500 shadow-[0_0_25px_rgba(249,115,22,0.35)]">
            <LockKeyhole className="h-5 w-5" />
          </div>
          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.22em] text-orange-300">Project Apeiron</p>
            <h1 className="text-xl font-bold">Secure Control Plane</h1>
          </div>
        </div>
        <label className="mb-4 block text-sm text-slate-300">
          Username
          <input
            value={username}
            onChange={(event) => setUsername(event.target.value)}
            autoComplete="username"
            required
            minLength={3}
            className="mt-2 w-full rounded-xl border border-white/10 bg-black/25 px-4 py-3 text-white outline-none focus:border-orange-500"
          />
        </label>
        <label className="mb-3 block text-sm text-slate-300">
          Password
          <input
            type="password"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
            autoComplete="current-password"
            required
            minLength={12}
            className="mt-2 w-full rounded-xl border border-white/10 bg-black/25 px-4 py-3 text-white outline-none focus:border-orange-500"
          />
        </label>
        {error ? <p role="alert" className="mb-3 text-sm text-red-300">{error}</p> : null}
        <button
          type="submit"
          disabled={submitting}
          className="mt-2 flex w-full items-center justify-center rounded-xl bg-gradient-to-r from-orange-600 to-amber-500 px-4 py-3 font-semibold text-white disabled:opacity-60"
        >
          {submitting ? <LoaderCircle className="h-5 w-5 animate-spin" /> : 'Sign in'}
        </button>
      </form>
    </main>
  );
};
