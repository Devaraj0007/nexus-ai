"use client";

import { Camera, Maximize2, X } from "lucide-react";
import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { api } from "@/lib/api";
import { useNexusStore } from "@/stores/useNexusStore";

export default function ScreenshotViewer() {
  const path = useNexusStore((s) => s.currentScreenshot);
  const [expanded, setExpanded] = useState(false);
  const [cacheBust, setCacheBust] = useState(0);

  useEffect(() => setCacheBust((v) => v + 1), [path]);

  const src = `${api.screenshotUrl(path)}?v=${cacheBust}`;

  return (
    <>
      <div className="glass overflow-hidden rounded-xl">
        <div className="flex items-center justify-between px-4 py-2.5">
          <span className="panel-title">Desktop view</span>
          <div className="flex items-center gap-1">
            <button
              onClick={() => setCacheBust((v) => v + 1)}
              title="Refresh"
              className="focus-ring rounded-md p-1.5 text-slate-500 hover:text-slate-300"
            >
              <Camera className="h-3.5 w-3.5" />
            </button>
            <button
              onClick={() => setExpanded(true)}
              title="Expand"
              className="focus-ring rounded-md p-1.5 text-slate-500 hover:text-slate-300"
            >
              <Maximize2 className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        <button
          onClick={() => setExpanded(true)}
          className="block w-full border-t border-white/[0.06]"
        >
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={src}
            alt="Latest desktop capture"
            className="aspect-video w-full bg-void-950 object-cover object-top"
            onError={(e) => {
              (e.currentTarget as HTMLImageElement).style.opacity = "0.15";
            }}
          />
        </button>
      </div>

      <AnimatePresence>
        {expanded && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={() => setExpanded(false)}
            className="fixed inset-0 z-50 flex items-center justify-center bg-void-950/90 p-6 backdrop-blur"
          >
            <button
              className="focus-ring absolute right-5 top-5 rounded-lg border border-white/10 bg-void-850 p-2 text-slate-300"
              onClick={() => setExpanded(false)}
            >
              <X className="h-4 w-4" />
            </button>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <motion.img
              initial={{ scale: 0.97 }}
              animate={{ scale: 1 }}
              src={src}
              alt="Desktop capture, expanded"
              className="max-h-full max-w-full rounded-lg border border-white/10 shadow-glass"
            />
          </motion.div>
        )}
      </AnimatePresence>
    </>
  );
}
