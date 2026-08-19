"use client";

import { AnimatePresence, motion } from "framer-motion";
import { AlertTriangle, CheckCircle2, Info, X, XCircle } from "lucide-react";
import { useEffect } from "react";
import { useNexusStore } from "@/stores/useNexusStore";
import type { Notification } from "@/types";

const TONE: Record<Notification["tone"], { icon: React.ElementType; classes: string }> = {
  info: { icon: Info, classes: "border-cortex/30 text-cortex" },
  success: { icon: CheckCircle2, classes: "border-signal-ok/30 text-signal-ok" },
  warn: { icon: AlertTriangle, classes: "border-signal-warn/30 text-signal-warn" },
  error: { icon: XCircle, classes: "border-signal-risk/30 text-signal-risk" },
};

function Toast({ notification }: { notification: Notification }) {
  const dismiss = useNexusStore((s) => s.dismissNotification);
  const { icon: Icon, classes } = TONE[notification.tone];

  useEffect(() => {
    const timer = setTimeout(() => dismiss(notification.id), 7000);
    return () => clearTimeout(timer);
  }, [notification.id, dismiss]);

  return (
    <motion.div
      layout
      initial={{ opacity: 0, x: 24, scale: 0.97 }}
      animate={{ opacity: 1, x: 0, scale: 1 }}
      exit={{ opacity: 0, x: 24, scale: 0.97 }}
      transition={{ type: "spring", stiffness: 300, damping: 26 }}
      className={`glass flex w-80 items-start gap-2.5 rounded-xl border-l-2 p-3 ${classes}`}
    >
      <Icon className="mt-0.5 h-4 w-4 shrink-0" />
      <div className="min-w-0 flex-1">
        <p className="text-xs font-semibold text-slate-200">{notification.title}</p>
        <p className="mt-0.5 break-words text-[11px] leading-relaxed text-slate-400">
          {notification.body}
        </p>
      </div>
      <button
        onClick={() => dismiss(notification.id)}
        className="focus-ring rounded p-0.5 text-slate-600 hover:text-slate-300"
      >
        <X className="h-3 w-3" />
      </button>
    </motion.div>
  );
}

export default function NotificationCenter() {
  const notifications = useNexusStore((s) => s.notifications);

  return (
    <div className="pointer-events-none fixed bottom-24 right-5 z-40 flex flex-col-reverse gap-2">
      <AnimatePresence initial={false}>
        {notifications.map((n) => (
          <div key={n.id} className="pointer-events-auto">
            <Toast notification={n} />
          </div>
        ))}
      </AnimatePresence>
    </div>
  );
}
