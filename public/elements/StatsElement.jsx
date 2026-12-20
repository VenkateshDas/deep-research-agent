import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import { Clock, Zap, Database, Cpu, BarChart3 } from "lucide-react"

export default function StatsElement() {
  const formatNumber = (num) => {
    if (num >= 1000000) {
      return (num / 1000000).toFixed(1) + 'M'
    } else if (num >= 1000) {
      return (num / 1000).toFixed(1) + 'K'
    }
    return num.toString()
  }

  const formatDuration = (seconds) => {
    if (seconds < 1) {
      return `${(seconds * 1000).toFixed(0)}ms`
    } else if (seconds < 60) {
      return `${seconds.toFixed(2)}s`
    } else {
      const minutes = Math.floor(seconds / 60)
      const remainingSeconds = seconds % 60
      return `${minutes}m ${remainingSeconds.toFixed(0)}s`
    }
  }

const formatMetricKey = (key) => {
  return key
    .replace(/_/g, ' ')
    .split(' ')
    .map(word => word.charAt(0).toUpperCase() + word.slice(1).toLowerCase())
    .join(' ');
};

const formatMetricValue = (key, value) => {
  if (typeof value !== 'number') return value;
  const lowerKey = key.toLowerCase();
  if (lowerKey.includes('token')) {
    return formatNumber(value);
  } else if (lowerKey.includes('time')) {
    return formatDuration(value);
  }
  return formatNumber(value);
};

  const totalTokens = props.totalTokens || (props.inputTokens || 0) + (props.outputTokens || 0)
  const inputPercentage = totalTokens > 0 ? ((props.inputTokens || 0) / totalTokens * 100).toFixed(1) : 0
  const outputPercentage = totalTokens > 0 ? ((props.outputTokens || 0) / totalTokens * 100).toFixed(1) : 0

  return (
    <Card className="w-full max-w-2xl bg-white dark:bg-gray-900 border border-gray-200 dark:border-gray-700 shadow-sm">
      <CardHeader className="pb-4 border-b border-gray-200 dark:border-gray-700">
        <div className="flex items-center gap-3">
          <Zap className="h-5 w-5 text-blue-600 dark:text-blue-400" />
          <CardTitle className="text-xl font-bold text-gray-900 dark:text-gray-100">
            Performance Metrics
          </CardTitle>
        </div>
      </CardHeader>
      <CardContent className="pt-4 space-y-4">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="space-y-4">
            {/* Model and Provider */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 w-full">
              <div className="space-y-1">
                <div className="flex items-center gap-2 text-sm text-gray-600 dark:text-gray-400">
                  <Cpu className="h-4 w-4" />
                  <span>Model</span>
                </div>
                <div className="text-base font-semibold text-gray-900 dark:text-gray-100">
                  {props.modelName || 'Unknown Model'}
                </div>
              </div>
              <div className="space-y-1">
                <div className="flex items-center gap-2 text-sm text-gray-600 dark:text-gray-400">
                  <BarChart3 className="h-4 w-4" />
                  <span>Provider</span>
                </div>
                <Badge variant="secondary" className="text-sm">
                  {props.provider || 'Unknown Provider'}
                </Badge>
              </div>
            </div>

            {/* Duration */}
            {props.duration && (
              <div className="space-y-1">
                <div className="flex items-center gap-2 text-sm text-gray-600 dark:text-gray-400">
                  <Clock className="h-4 w-4" />
                  <span>Response Time</span>
                </div>
                <div className="text-lg font-semibold text-gray-900 dark:text-gray-100">
                  {formatDuration(props.duration)}
                </div>
              </div>
            )}
          </div>

          <div className="space-y-4">

            {/* Token Usage */}
            {(props.inputTokens || props.outputTokens || props.totalTokens) && (
              <div className="space-y-3">
                <div className="flex items-center gap-2">
                  <Database className="h-4 w-4 text-blue-600 dark:text-blue-400" />
                  <h3 className="text-base font-semibold text-gray-900 dark:text-gray-100">Token Usage</h3>
                </div>
                <div className="space-y-1 text-sm">
                  {props.inputTokens && (
                    <div className="flex justify-between">
                      <span className="text-gray-600 dark:text-gray-400">Input Tokens</span>
                      <span className="font-semibold text-gray-900 dark:text-gray-100">
                        {formatNumber(props.inputTokens)} ({inputPercentage}%)
                      </span>
                    </div>
                  )}
                  {props.outputTokens && (
                    <div className="flex justify-between">
                      <span className="text-gray-600 dark:text-gray-400">Output Tokens</span>
                      <span className="font-semibold text-gray-900 dark:text-gray-100">
                        {formatNumber(props.outputTokens)} ({outputPercentage}%)
                      </span>
                    </div>
                  )}
                  {totalTokens > 0 && (
                    <div className="flex justify-between pt-2 border-t border-gray-200 dark:border-gray-700 font-bold">
                      <span>Total Tokens</span>
                      <span className="text-blue-600 dark:text-blue-400">
                        {formatNumber(totalTokens)} (100%)
                      </span>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* Additional Metrics */}
            {props.additionalMetrics && Object.keys(props.additionalMetrics).length > 0 && (
              <div className="space-y-3">
                <div className="flex items-center gap-2">
                  <BarChart3 className="h-4 w-4 text-gray-600 dark:text-gray-400" />
                  <span className="font-medium text-gray-700 dark:text-gray-300">Additional Metrics</span>
                </div>
                <div className="space-y-1 text-sm">
                  {Object.entries(props.additionalMetrics).map(([key, value]) => (
                    <div key={key} className="flex justify-between">
                      <span className="text-gray-600 dark:text-gray-400">{formatMetricKey(key)}</span>
                      <span className="font-semibold text-gray-900 dark:text-gray-100">
                        {formatMetricValue(key, value)}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}
            </div>
          </div>
      </CardContent>
    </Card>
  )
}