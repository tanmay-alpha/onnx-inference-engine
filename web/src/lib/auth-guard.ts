import { redirect, type ParsedLocation } from "@tanstack/react-router";
import { sessionStatus } from "./api";

/**
 * `beforeLoad` guard for protected routes: redirects to /login (and back here
 * after signing in) unless a valid, unexpired JWT is stored. Guarded routes
 * set `ssr: false` so this runs in the browser, where the token
 * (localStorage) lives.
 */
export function requireAuth({ location }: { location: ParsedLocation }) {
  const status = sessionStatus();
  if (status !== "valid") {
    throw redirect({
      to: "/login",
      search: { redirect: location.href, expired: status === "expired" || undefined },
    });
  }
}
