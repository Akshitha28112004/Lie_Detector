import { useState, useEffect } from "react";
import "@/App.css";
import { BrowserRouter, Routes, Route } from "react-router-dom";
import axios from "axios";
import { Upload, Shield, CheckCircle2, XCircle, History, BarChart3 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useToast } from "@/hooks/use-toast";
import { Toaster } from "@/components/ui/sonner";
import { toast } from "sonner";

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;
const API = `${BACKEND_URL}/api`;

const Home = () => {
  const [file, setFile] = useState(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [stats, setStats] = useState({ total_analyses: 0, deceptive_count: 0, truthful_count: 0 });
  const [dragActive, setDragActive] = useState(false);

  useEffect(() => {
    fetchHistory();
    fetchStats();
  }, []);

  const fetchHistory = async () => {
    try {
      const response = await axios.get(`${API}/history`);
      setHistory(response.data);
    } catch (error) {
      console.error("Error fetching history:", error);
    }
  };

  const fetchStats = async () => {
    try {
      const response = await axios.get(`${API}/stats`);
      setStats(response.data);
    } catch (error) {
      console.error("Error fetching stats:", error);
    }
  };

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);

    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      const droppedFile = e.dataTransfer.files[0];
      if (droppedFile.type.startsWith("video/")) {
        setFile(droppedFile);
        setResult(null);
      } else {
        toast.error("Please upload a video file (.mp4, .avi, .mov)");
      }
    }
  };

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      const selectedFile = e.target.files[0];
      if (selectedFile.type.startsWith("video/")) {
        setFile(selectedFile);
        setResult(null);
      } else {
        toast.error("Please upload a video file (.mp4, .avi, .mov)");
      }
    }
  };

  const handleAnalyze = async () => {
    if (!file) {
      toast.error("Please select a video file first");
      return;
    }

    setAnalyzing(true);
    setResult(null);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await axios.post(`${API}/analyze`, formData, {
        headers: {
          "Content-Type": "multipart/form-data",
        },
      });

      setResult(response.data);
      toast.success("Analysis complete!");
      fetchHistory();
      fetchStats();
    } catch (error) {
      console.error("Error analyzing video:", error);
      toast.error(error.response?.data?.detail || "Analysis failed. Please try again.");
    } finally {
      setAnalyzing(false);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-950 via-slate-900 to-slate-950">
      <Toaster position="top-right" />
      
      {/* Header */}
      <div className="bg-slate-900/50 border-b border-slate-800 backdrop-blur-sm">
        <div className="container mx-auto px-4 py-6">
          <div className="flex items-center gap-3">
            <Shield className="w-8 h-8 text-cyan-400" />
            <h1 className="text-3xl font-bold text-white">Lie Detector</h1>
          </div>
          <p className="text-slate-400 mt-2">AI-powered multimodal deception detection system</p>
        </div>
      </div>

      <div className="container mx-auto px-4 py-8">
        <Tabs defaultValue="analyze" className="space-y-6">
          <TabsList className="bg-slate-800 border border-slate-700">
            <TabsTrigger value="analyze" data-testid="analyze-tab">
              <Upload className="w-4 h-4 mr-2" />
              Analyze
            </TabsTrigger>
            <TabsTrigger value="history" data-testid="history-tab">
              <History className="w-4 h-4 mr-2" />
              History
            </TabsTrigger>
            <TabsTrigger value="stats" data-testid="stats-tab">
              <BarChart3 className="w-4 h-4 mr-2" />
              Statistics
            </TabsTrigger>
          </TabsList>

          {/* Analyze Tab */}
          <TabsContent value="analyze" className="space-y-6">
            <Card className="bg-slate-900/50 border-slate-800 backdrop-blur-sm">
              <CardHeader>
                <CardTitle className="text-white">Upload Video for Analysis</CardTitle>
                <CardDescription className="text-slate-400">
                  Upload a video file to detect deceptive behavior using multimodal AI analysis
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-6">
                {/* File Upload Area */}
                <div
                  className={`border-2 border-dashed rounded-xl p-12 text-center transition-all ${
                    dragActive
                      ? "border-cyan-500 bg-cyan-500/10"
                      : "border-slate-700 bg-slate-800/30 hover:border-slate-600"
                  }`}
                  onDragEnter={handleDrag}
                  onDragLeave={handleDrag}
                  onDragOver={handleDrag}
                  onDrop={handleDrop}
                  data-testid="upload-dropzone"
                >
                  <Upload className="w-16 h-16 mx-auto mb-4 text-slate-500" />
                  <h3 className="text-lg font-semibold text-white mb-2">
                    {file ? file.name : "Drag and drop your video here"}
                  </h3>
                  <p className="text-slate-400 mb-4">or click to browse</p>
                  <input
                    type="file"
                    accept="video/*"
                    onChange={handleFileChange}
                    className="hidden"
                    id="file-upload"
                    data-testid="file-input"
                  />
                  <label htmlFor="file-upload">
                    <Button
                      type="button"
                      variant="outline"
                      className="bg-slate-800 border-slate-700 text-white hover:bg-slate-700"
                      onClick={() => document.getElementById("file-upload").click()}
                      data-testid="browse-button"
                    >
                      Browse Files
                    </Button>
                  </label>
                  <p className="text-xs text-slate-500 mt-4">Supported formats: MP4, AVI, MOV</p>
                </div>

                {/* Analyze Button */}
                {file && (
                  <Button
                    onClick={handleAnalyze}
                    disabled={analyzing}
                    className="w-full bg-cyan-600 hover:bg-cyan-700 text-white font-semibold py-6 text-lg"
                    data-testid="analyze-button"
                  >
                    {analyzing ? (
                      <>
                        <div className="animate-spin rounded-full h-5 w-5 border-b-2 border-white mr-3"></div>
                        Analyzing...
                      </>
                    ) : (
                      "Analyze Video"
                    )}
                  </Button>
                )}

                {/* Result Display */}
                {result && (
                  <Card
                    className={`border-2 ${
                      result.prediction === "Truthful"
                        ? "bg-emerald-500/10 border-emerald-500"
                        : "bg-rose-500/10 border-rose-500"
                    }`}
                    data-testid="result-card"
                  >
                    <CardContent className="pt-6">
                      <div className="flex items-center justify-between mb-4">
                        <div className="flex items-center gap-3">
                          {result.prediction === "Truthful" ? (
                            <CheckCircle2 className="w-12 h-12 text-emerald-500" />
                          ) : (
                            <XCircle className="w-12 h-12 text-rose-500" />
                          )}
                          <div>
                            <h3 className="text-2xl font-bold text-white" data-testid="result-prediction">
                              {result.prediction}
                            </h3>
                            <p className="text-sm text-slate-400" data-testid="result-filename">
                              File: {result.filename}
                            </p>
                          </div>
                        </div>
                        <div className="text-right">
                          <p className="text-3xl font-bold text-white" data-testid="result-confidence">
                            {(result.confidence * 100).toFixed(1)}%
                          </p>
                          <p className="text-sm text-slate-400">Confidence</p>
                        </div>
                      </div>

                      <div className="space-y-3">
                        <div>
                          <div className="flex justify-between text-sm mb-1">
                            <span className="text-rose-400">Deceptive</span>
                            <span className="text-rose-400" data-testid="deceptive-prob">
                              {(result.deceptive_probability * 100).toFixed(1)}%
                            </span>
                          </div>
                          <Progress
                            value={result.deceptive_probability * 100}
                            className="h-3 bg-slate-800"
                          />
                        </div>
                        <div>
                          <div className="flex justify-between text-sm mb-1">
                            <span className="text-emerald-400">Truthful</span>
                            <span className="text-emerald-400" data-testid="truthful-prob">
                              {(result.truthful_probability * 100).toFixed(1)}%
                            </span>
                          </div>
                          <Progress
                            value={result.truthful_probability * 100}
                            className="h-3 bg-slate-800"
                          />
                        </div>
                      </div>
                    </CardContent>
                  </Card>
                )}
              </CardContent>
            </Card>
          </TabsContent>

          {/* History Tab */}
          <TabsContent value="history">
            <Card className="bg-slate-900/50 border-slate-800 backdrop-blur-sm">
              <CardHeader>
                <CardTitle className="text-white">Analysis History</CardTitle>
                <CardDescription className="text-slate-400">Recent deception detection analyses</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="space-y-3">
                  {history.length === 0 ? (
                    <p className="text-slate-500 text-center py-8">No analyses yet</p>
                  ) : (
                    history.map((item) => (
                      <div
                        key={item.id}
                        className="flex items-center justify-between p-4 bg-slate-800/50 rounded-lg border border-slate-700 hover:border-slate-600 transition-colors"
                        data-testid="history-item"
                      >
                        <div className="flex items-center gap-3">
                          {item.prediction === "Truthful" ? (
                            <CheckCircle2 className="w-6 h-6 text-emerald-500" />
                          ) : (
                            <XCircle className="w-6 h-6 text-rose-500" />
                          )}
                          <div>
                            <p className="font-semibold text-white">{item.filename}</p>
                            <p className="text-xs text-slate-400">
                              {new Date(item.timestamp).toLocaleString()}
                            </p>
                          </div>
                        </div>
                        <div className="text-right">
                          <p className="font-semibold text-white">{item.prediction}</p>
                          <p className="text-xs text-slate-400">
                            {(item.confidence * 100).toFixed(1)}% confidence
                          </p>
                        </div>
                      </div>
                    ))
                  )}
                </div>
              </CardContent>
            </Card>
          </TabsContent>

          {/* Stats Tab */}
          <TabsContent value="stats">
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              <Card className="bg-slate-900/50 border-slate-800 backdrop-blur-sm">
                <CardHeader>
                  <CardTitle className="text-white">Total Analyses</CardTitle>
                </CardHeader>
                <CardContent>
                  <p className="text-4xl font-bold text-cyan-400" data-testid="total-analyses">
                    {stats.total_analyses}
                  </p>
                </CardContent>
              </Card>
              <Card className="bg-rose-500/10 border-rose-500/50">
                <CardHeader>
                  <CardTitle className="text-white">Deceptive</CardTitle>
                </CardHeader>
                <CardContent>
                  <p className="text-4xl font-bold text-rose-400" data-testid="deceptive-count">
                    {stats.deceptive_count}
                  </p>
                </CardContent>
              </Card>
              <Card className="bg-emerald-500/10 border-emerald-500/50">
                <CardHeader>
                  <CardTitle className="text-white">Truthful</CardTitle>
                </CardHeader>
                <CardContent>
                  <p className="text-4xl font-bold text-emerald-400" data-testid="truthful-count">
                    {stats.truthful_count}
                  </p>
                </CardContent>
              </Card>
            </div>
          </TabsContent>
        </Tabs>
      </div>
    </div>
  );
};

function App() {
  return (
    <div className="App">
      <BrowserRouter>
        <Routes>
          <Route path="/" element={<Home />} />
        </Routes>
      </BrowserRouter>
    </div>
  );
}

export default App;
