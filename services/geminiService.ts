
import { GoogleGenAI, Type } from "@google/genai";
import type { SummaryData } from '../types';

if (!process.env.API_KEY) {
    throw new Error("API_KEY environment variable not set");
}

const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });

const summarySchema = {
    type: Type.OBJECT,
    properties: {
        summary: {
            type: Type.STRING,
            description: "A brief, concise summary of the entire document, capturing the main topics and conclusions. This should be a single paragraph."
        },
        key_points: {
            type: Type.ARRAY,
            description: "A list of the most important key points, takeaways, or concepts from the document. Each point should be a complete sentence.",
            items: {
                type: Type.STRING,
                description: "A single key point from the document."
            }
        }
    },
    required: ["summary", "key_points"]
};

export async function generateSummaryAndKeyPoints(documentText: string): Promise<SummaryData> {
    try {
        const response = await ai.models.generateContent({
            model: 'gemini-2.5-flash',
            contents: `Please act as an expert analyst. Read the following document about Large Language Models and provide a brief summary and a list of key points.
            
            DOCUMENT:
            ---
            ${documentText}
            ---
            `,
            config: {
                responseMimeType: "application/json",
                responseSchema: summarySchema,
                temperature: 0.2,
            }
        });

        const jsonText = response.text.trim();
        const parsedData = JSON.parse(jsonText);

        // Basic validation to ensure the response matches the expected structure
        if (typeof parsedData.summary === 'string' && Array.isArray(parsedData.key_points)) {
            return parsedData as SummaryData;
        } else {
            throw new Error("Invalid data structure received from API.");
        }

    } catch (error) {
        console.error("Error calling Gemini API:", error);
        throw new Error("Failed to generate summary. Please check the API key and network connection.");
    }
}
