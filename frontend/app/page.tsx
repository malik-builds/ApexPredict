import { RacePrediction } from "@/components/RacePrediction";

export default function Home() {
  return (
    <div className="mx-auto max-w-6xl px-4 py-10 sm:px-6 lg:px-8">
      <header className="mb-12 border-b border-neutral-800 pb-8">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h1 className="text-4xl font-bold tracking-tight text-white">
              Apex<span className="text-[#e10600]">Predict</span>
            </h1>
            <p className="mt-2 text-neutral-400">ML-powered F1 race predictions</p>
          </div>
          <p className="max-w-xs text-right text-xs text-neutral-600">
            Telemetry-style readout · ensemble regressor · time-series CV
          </p>
        </div>
      </header>
      <RacePrediction />
    </div>
  );
}
