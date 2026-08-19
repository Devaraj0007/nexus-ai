"use client";

/**
 * Memory Center: the approved knowledge store (phase 9.9).
 *
 * Users can see exactly what Nexus has been given, what trust level it carries,
 * and remove any of it. Two things this panel is careful about:
 *
 * - **Trust is shown, not hidden.** A document ingested from a web page and one
 *   the user wrote are not the same thing, and the label says so.
 * - **Stale chunks are surfaced.** Embeddings from a different provider cannot
 *   be searched, and a store that silently returns nothing is worse than one
 *   that says why.
 */

import { Database, FileText, Loader2, Plus, Trash2 } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api } from "@/lib/api";
import { useNexusStore } from "@/stores/useNexusStore";
import type { KnowledgeDocument, KnowledgeStats } from "@/types";

const TRUST_TONE: Record<string, string> = {
  system: "text-cortex",
  trusted: "text-signal-ok",
  user_approved: "text-slate-300",
  untrusted: "text-signal-warn",
  external: "text-signal-warn",
};

export default function KnowledgePanel() {
  const [stats, setStats] = useState<KnowledgeStats | null>(null);
  const [documents, setDocuments] = useState<KnowledgeDocument[]>([]);
  const [busy, setBusy] = useState(false);
  const [adding, setAdding] = useState(false);
  const [title, setTitle] = useState("");
  const [text, setText] = useState("");
  const pushNotification = useNexusStore((s) => s.pushNotification);

  const refresh = useCallback(async () => {
    try {
      const data = await api.knowledge();
      setStats(data.stats);
      setDocuments(data.documents);
    } catch {
      /* the connection indicator already reports a dead backend */
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const submit = async () => {
    if (!text.trim()) return;
    setBusy(true);
    try {
      const result = await api.addKnowledge({ text, title: title || "Untitled note" });
      pushNotification({
        tone: "success",
        title: "Indexed",
        body: `${result.chunks} chunk(s) added`,
      });
      setText("");
      setTitle("");
      setAdding(false);
      await refresh();
    } catch (error) {
      pushNotification({
        tone: "error",
        title: "Could not index that",
        body: error instanceof Error ? error.message : String(error),
      });
    } finally {
      setBusy(false);
    }
  };

  const forget = async (doc: KnowledgeDocument) => {
    setBusy(true);
    try {
      await api.forgetKnowledge(doc.doc_id);
      await refresh();
    } catch (error) {
      pushNotification({
        tone: "error",
        title: "Could not remove it",
        body: error instanceof Error ? error.message : String(error),
      });
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="glass flex min-h-0 flex-col rounded-xl p-3" aria-label="Knowledge store">
      <header className="mb-2 flex items-center justify-between">
        <h2 className="panel-title flex items-center gap-1.5">
          <Database className="h-3 w-3" aria-hidden />
          Approved knowledge
        </h2>
        <button
          onClick={() => setAdding((v) => !v)}
          className="focus-ring flex items-center gap-1 rounded border border-white/10 px-2 py-0.5 text-[10px] text-slate-400 hover:text-slate-200"
          aria-expanded={adding}
        >
          <Plus className="h-3 w-3" aria-hidden />
          Add
        </button>
      </header>

      {stats && (
        <p className="mb-2 text-[10px] text-slate-500">
          {stats.documents} document(s) · {stats.searchable} searchable ·{" "}
          {stats.remote_embeddings ? "NVIDIA embeddings" : "local lexical embeddings"}
          {stats.stale > 0 && (
            <span className="text-signal-warn">
              {" "}
              · {stats.stale} chunk(s) embedded by a different provider — re-add them to search
            </span>
          )}
          {!stats.enabled && <span className="text-signal-warn"> · retrieval is disabled</span>}
        </p>
      )}

      {adding && (
        <div className="mb-2 space-y-1.5 rounded-lg border border-white/[0.06] p-2">
          <input
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder="Title"
            aria-label="Document title"
            className="focus-ring w-full rounded border border-white/10 bg-void-900 px-2 py-1 text-xs text-slate-200 placeholder:text-slate-600"
          />
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Paste the text Nexus should be able to refer to…"
            aria-label="Document text"
            rows={5}
            className="focus-ring scrollbar-thin w-full resize-none rounded border border-white/10 bg-void-900 px-2 py-1 text-xs text-slate-200 placeholder:text-slate-600"
          />
          <div className="flex justify-end gap-1.5">
            <button
              onClick={() => setAdding(false)}
              className="focus-ring rounded px-2 py-1 text-[10px] text-slate-500 hover:text-slate-300"
            >
              Cancel
            </button>
            <button
              onClick={() => void submit()}
              disabled={busy || !text.trim()}
              className="focus-ring flex items-center gap-1 rounded bg-cortex/15 px-2 py-1 text-[10px] text-cortex disabled:opacity-40"
            >
              {busy && <Loader2 className="h-3 w-3 animate-spin" aria-hidden />}
              Index it
            </button>
          </div>
        </div>
      )}

      <ul className="scrollbar-thin min-h-0 flex-1 space-y-1 overflow-y-auto">
        {documents.length === 0 && (
          <li className="px-1 py-3 text-xs text-slate-600">
            Nothing indexed. Nexus answers questions from its own documentation only once you add
            some.
          </li>
        )}
        {documents.map((doc) => (
          <li
            key={doc.doc_id}
            className="flex items-center gap-2 rounded border border-white/[0.05] bg-void-850/40 px-2 py-1.5"
          >
            <FileText className="h-3 w-3 shrink-0 text-slate-600" aria-hidden />
            <span className="min-w-0 flex-1">
              <span className="block truncate text-xs text-slate-300" title={doc.source}>
                {doc.title || doc.source}
              </span>
              <span className="block truncate text-[10px] text-slate-600">
                {doc.chunks} chunk(s) · {Math.round(doc.chars / 100) / 10}k chars
              </span>
            </span>
            <span
              className={`shrink-0 text-[9px] uppercase tracking-wider ${TRUST_TONE[doc.trust] ?? "text-slate-500"}`}
              title={`Trust level: ${doc.trust}`}
            >
              {doc.trust.replace("_", " ")}
            </span>
            <button
              onClick={() => void forget(doc)}
              disabled={busy}
              className="focus-ring shrink-0 rounded p-1 text-slate-600 hover:text-signal-risk disabled:opacity-40"
              aria-label={`Forget ${doc.title || doc.source}`}
            >
              <Trash2 className="h-3.5 w-3.5" />
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
