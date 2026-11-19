import { useCallback, useEffect, useRef, useState } from "react";
import { AUTH_CHANGE_EVENT, getHealth, getToken, type HealthInfo } from "./api";

export type BackendHealth =
  | { status: "checking" }
  | { status: "online"; info: HealthInfo }
  | { status: "offline"; error: string };

/** Polls GET /health once on mount (and on demand) so pages can show an explicit offline state. */
export function useBackendHealth(): BackendHealth & { recheck: () => void } {
  const [health, setHealth] = useState<BackendHealth>({ status: "checking" });
  // Only the latest check may set state (a slow earlier answer must not win).
  const seq = useRef(0);

  const recheck = useCallback(() => {
    const id = ++seq.current;
    setHealth({ status: "checking" });
    getHealth().then(
      (info) => {
        if (id === seq.current) setHealth({ status: "online", info });
      },
      (e: unknown) => {
        if (id === seq.current) {
          setHealth({ status: "offline", error: e instanceof Error ? e.message : String(e) });
        }
      },
    );
  }, []);

  useEffect(recheck, [recheck]);

  return { ...health, recheck };
}

/**
 * Client-side login state: null until mounted (so SSR and hydration agree),
 * then follows login, logout, token expiry and other tabs.
 */
export function useIsLoggedIn(): boolean | null {
  const [loggedIn, setLoggedIn] = useState<boolean | null>(null);
  useEffect(() => {
    const read = () => setLoggedIn(!!getToken());
    read();
    window.addEventListener(AUTH_CHANGE_EVENT, read);
    window.addEventListener("storage", read);
    return () => {
      window.removeEventListener(AUTH_CHANGE_EVENT, read);
      window.removeEventListener("storage", read);
    };
  }, []);
  return loggedIn;
}
