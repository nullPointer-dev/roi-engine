/**
 * The judge's provenance in words: a batch answer ("Judged in the 20 Dec batch by …")
 * or a live one ("Judged live on 21 Dec at 14:02 by … in 3.4 s").
 */
import type { S } from "../api/client";

export function provenance(j: S["JudgeProvenance"], locale: string, timeZone: string): string {
  const at = j.at ?? "";
  const timed = at.length > 10; // an ISO time; older batch answers carry only the date
  const when = at ? new Date(timed ? at : `${at}T12:00:00Z`) : null;
  const day = when
    ? new Intl.DateTimeFormat(locale, { day: "numeric", month: "short", timeZone }).format(when)
    : null;
  const time =
    when && timed
      ? new Intl.DateTimeFormat(locale, {
          hour: "2-digit",
          minute: "2-digit",
          hour12: false,
          timeZone,
        }).format(when)
      : null;
  const fast =
    j.latency_s != null
      ? ` in ${new Intl.NumberFormat(locale, { maximumFractionDigits: 1 }).format(j.latency_s)} s`
      : "";
  if (j.live)
    return `Judged live${day ? ` on ${day}` : ""}${time ? ` at ${time}` : ""} by ${j.model}${fast}.`;
  return `Judged in the ${day ?? "earlier"} batch${time ? ` at ${time}` : ""} by ${j.model}${fast}.`;
}
