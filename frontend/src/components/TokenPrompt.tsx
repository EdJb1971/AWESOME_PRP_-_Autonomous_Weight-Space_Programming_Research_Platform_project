import { useState } from "react";
import type { FormEvent } from "react";
import { apiClient, setAuthToken } from "../api/client";

export function TokenPrompt({ onConnected }: { onConnected: () => void }) {
  const [token, setToken] = useState("");
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");

  async function connect(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setPending(true);
    setError("");
    setAuthToken(token.trim());
    try {
      await apiClient.getSystemResources();
      setToken("");
      onConnected();
    } catch (err) {
      setAuthToken("");
      setError(err instanceof Error ? err.message : "Unable to connect to the engine.");
    } finally {
      setPending(false);
    }
  }

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100 flex items-center justify-center p-6">
      <form onSubmit={connect} className="w-full max-w-md space-y-5 rounded-xl border border-slate-800 bg-slate-900 p-8">
        <h1 className="text-xl font-semibold">Connect to WeightForge</h1>
        <p className="text-sm text-slate-400">
          Enter the bearer token printed in your engine terminal at startup.
          It is saved for this browser tab’s session.
        </p>
        <div className="space-y-2">
          <label htmlFor="engine-token" className="block text-sm">Engine token</label>
          <input id="engine-token" type="password" autoComplete="off" autoFocus required
            disabled={pending} value={token} onChange={(event) => setToken(event.target.value)}
            aria-describedby={error ? "token-error" : undefined}
            className="w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 focus:outline-2 focus:outline-indigo-500" />
        </div>
        {error && <p id="token-error" role="alert" className="text-sm text-rose-400">{error}</p>}
        <button type="submit" disabled={pending || !token.trim()}
          className="w-full rounded-md bg-indigo-600 px-4 py-2 text-sm font-medium disabled:opacity-50">
          {pending ? "Connecting…" : "Connect"}
        </button>
      </form>
    </main>
  );
}
