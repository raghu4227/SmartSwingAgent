/**
 * ChromaDB knowledge base status indicator.
 */
import { useFetch } from "../hooks/useApi";
import { Database } from "lucide-react";

export default function RAGStatus() {
  const { data, loading } = useFetch("/rag/stats", 60 * 60 * 1000); // refresh hourly

  if (loading) return null;

  const ok = data?.status === "ok";

  return (
    <div className={`flex items-center gap-2 text-xs px-3 py-1.5 rounded-full border
      ${ok
        ? "text-bull border-bull/30 bg-bull/10"
        : "text-bear border-bear/30 bg-bear/10"
      }`}
    >
      <Database size={11} />
      <span>RAG</span>
      {ok
        ? <span className="font-mono">{data.total_patterns?.toLocaleString()} patterns</span>
        : <span>Offline</span>
      }
    </div>
  );
}
