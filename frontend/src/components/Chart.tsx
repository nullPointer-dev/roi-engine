/** ECharts, tree-shaken to the chart types the pages use. */
import { BarChart, LineChart, SankeyChart } from "echarts/charts";
import {
  GridComponent,
  MarkLineComponent,
  MarkPointComponent,
  TooltipComponent,
} from "echarts/components";
import * as echarts from "echarts/core";
import { CanvasRenderer } from "echarts/renderers";
import ReactECharts from "echarts-for-react/lib/core";
import type { EChartsOption } from "echarts";

echarts.use([
  LineChart,
  BarChart,
  SankeyChart,
  GridComponent,
  TooltipComponent,
  MarkLineComponent,
  MarkPointComponent,
  CanvasRenderer,
]);

/**
 * What ECharts reports on a click: a mark point's dataIndex counts within the mark's own
 * data. A Sankey says whether a node or an edge was clicked (`dataType`).
 */
export type ChartClick = { componentType?: string; dataIndex: number; dataType?: string };

export function Chart({
  option,
  height,
  label,
  onClick,
}: {
  option: EChartsOption;
  height: number;
  /** What the chart shows, for screen readers; the page also carries a table view. */
  label: string;
  onClick?: (params: ChartClick) => void;
}) {
  return (
    <div role="img" aria-label={label}>
      <ReactECharts
        echarts={echarts}
        option={option}
        style={{ height, width: "100%" }}
        notMerge
        onEvents={onClick ? { click: onClick } : undefined}
      />
    </div>
  );
}
