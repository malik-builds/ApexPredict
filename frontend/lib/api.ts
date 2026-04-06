export function apiBase(): string {
  const u = process.env.NEXT_PUBLIC_API_URL ?? "";
  return u.replace(/\/$/, "");
}
