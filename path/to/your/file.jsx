<Tabs>
  <Tab label="Story Generator" />
</Tabs>
{activeTab === 'Data Analysis' && <DataAnalysisComponent />}
{activeTab === 'Model Insights' && <ModelInsightsComponent />}
{activeTab === 'About' && <AboutComponent />}
import DataAnalysisComponent from './DataAnalysisComponent';
import ModelInsightsComponent from './ModelInsightsComponent';
import AboutComponent from './AboutComponent';