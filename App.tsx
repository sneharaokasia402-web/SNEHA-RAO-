
import React, { useState, useCallback } from 'react';
import { DOCUMENT_TEXT } from './constants';
import { generateSummaryAndKeyPoints } from './services/geminiService';
import type { SummaryData } from './types';

const SparklesIcon: React.FC<{ className?: string }> = ({ className }) => (
  <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={1.5} stroke="currentColor" className={className}>
    <path strokeLinecap="round" strokeLinejoin="round" d="M9.813 15.904 9 18.75l-.813-2.846a4.5 4.5 0 0 0-3.09-3.09L2.25 12l2.846-.813a4.5 4.5 0 0 0 3.09-3.09L9 5.25l.813 2.846a4.5 4.5 0 0 0 3.09 3.09L15.75 12l-2.846.813a4.5 4.5 0 0 0-3.09 3.09ZM18.259 8.715 18 9.75l-.259-1.035a3.375 3.375 0 0 0-2.455-2.456L14.25 6l1.036-.259a3.375 3.375 0 0 0 2.455-2.456L18 2.25l.259 1.035a3.375 3.375 0 0 0 2.456 2.456L21.75 6l-1.035.259a3.375 3.375 0 0 0-2.456 2.456Z" />
  </svg>
);

const DocumentIcon: React.FC<{ className?: string }> = ({ className }) => (
  <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={1.5} stroke="currentColor" className={className}>
    <path strokeLinecap="round" strokeLinejoin="round" d="M19.5 14.25v-2.625a3.375 3.375 0 0 0-3.375-3.375h-1.5A1.125 1.125 0 0 1 13.5 7.125v-1.5a3.375 3.375 0 0 0-3.375-3.375H8.25m2.25 0H5.625c-.621 0-1.125.504-1.125 1.125v17.25c0 .621.504 1.125 1.125 1.125h12.75c.621 0 1.125-.504 1.125-1.125V11.25a9 9 0 0 0-9-9Z" />
  </svg>
);

const LoadingSpinner: React.FC = () => (
  <div className="flex justify-center items-center py-10">
    <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-purple-400"></div>
  </div>
);

const ErrorMessage: React.FC<{ message: string }> = ({ message }) => (
  <div className="bg-red-900/50 border border-red-700 text-red-200 px-4 py-3 rounded-lg relative" role="alert">
    <strong className="font-bold">Error: </strong>
    <span className="block sm:inline">{message}</span>
  </div>
);

const SummaryDisplay: React.FC<{ summary: string }> = ({ summary }) => (
  <div className="bg-gray-800/50 p-6 rounded-xl shadow-lg border border-gray-700">
    <h2 className="text-2xl font-bold text-purple-300 mb-4">Summary</h2>
    <p className="text-gray-300 leading-relaxed">{summary}</p>
  </div>
);

const KeyPointsDisplay: React.FC<{ points: string[] }> = ({ points }) => (
  <div className="bg-gray-800/50 p-6 rounded-xl shadow-lg border border-gray-700">
    <h2 className="text-2xl font-bold text-purple-300 mb-4">Key Points</h2>
    <ul className="space-y-3">
      {points.map((point, index) => (
        <li key={index} className="flex items-start">
          <svg className="w-5 h-5 text-purple-400 mr-3 mt-1 flex-shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z"></path>
          </svg>
          <span className="text-gray-300">{point}</span>
        </li>
      ))}
    </ul>
  </div>
);

export default function App() {
  const [summaryData, setSummaryData] = useState<SummaryData | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const handleSummarize = useCallback(async () => {
    setIsLoading(true);
    setError(null);
    setSummaryData(null);
    try {
      const result = await generateSummaryAndKeyPoints(DOCUMENT_TEXT);
      setSummaryData(result);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'An unknown error occurred.');
    } finally {
      setIsLoading(false);
    }
  }, []);

  return (
    <div className="min-h-screen bg-gray-900 text-gray-100 p-4 sm:p-6 md:p-8">
      <div className="max-w-4xl mx-auto">
        <header className="text-center mb-10">
          <div className="inline-block p-4 bg-purple-900/50 rounded-full border border-purple-700 mb-4">
            <SparklesIcon className="w-10 h-10 text-purple-300" />
          </div>
          <h1 className="text-4xl sm:text-5xl font-extrabold text-transparent bg-clip-text bg-gradient-to-r from-purple-400 to-pink-500">
            AI Document Summarizer
          </h1>
          <p className="mt-4 text-lg text-gray-400 max-w-2xl mx-auto">
            Powered by the Gemini API, this tool analyzes the provided whitepaper on Large Language Models to give you a concise summary and a list of key takeaways.
          </p>
        </header>

        <main>
          <div className="bg-gray-800 p-6 rounded-xl shadow-lg border border-gray-700 mb-8 flex flex-col sm:flex-row items-start sm:items-center">
            <div className="flex-shrink-0 mr-6 mb-4 sm:mb-0">
              <DocumentIcon className="w-16 h-16 text-gray-500" />
            </div>
            <div className="flex-grow">
              <h2 className="text-xl font-bold text-gray-200">Foundational Large Language Models & Text Generation</h2>
              <p className="text-gray-400 mt-1">A comprehensive whitepaper from Google.</p>
            </div>
            <button
              onClick={handleSummarize}
              disabled={isLoading}
              className="mt-4 sm:mt-0 w-full sm:w-auto flex-shrink-0 bg-purple-600 hover:bg-purple-700 disabled:bg-purple-900 disabled:cursor-not-allowed text-white font-bold py-3 px-6 rounded-lg transition-all duration-300 transform hover:scale-105 flex items-center justify-center shadow-lg"
            >
              {isLoading ? 'Analyzing...' : (
                <>
                  <SparklesIcon className="w-5 h-5 mr-2" />
                  Summarize & Extract
                </>
              )}
            </button>
          </div>

          <div className="space-y-8">
            {isLoading && <LoadingSpinner />}
            {error && <ErrorMessage message={error} />}
            {summaryData && (
              <>
                <SummaryDisplay summary={summaryData.summary} />
                <KeyPointsDisplay points={summaryData.key_points} />
              </>
            )}
          </div>
        </main>
      </div>
    </div>
  );
}
