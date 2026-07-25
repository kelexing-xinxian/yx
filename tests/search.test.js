const { test, expect } = require('@playwright/test');

test.describe('语义检索功能测试', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/');
    await page.getByRole('tab', { name: '语义检索' }).click();
    await page.waitForLoadState('domcontentloaded');
    await page.waitForTimeout(2000);
  });

  test('搜索页面标题正确显示', async ({ page }) => {
    const title = page.locator('.search-page-title');
    await expect(title.first()).toBeVisible();
    await expect(title.first()).toHaveText('语义检索');
  });

  test('搜索按钮存在', async ({ page }) => {
    await expect(page.getByRole('button', { name: '检索' })).toBeVisible();
  });

  test('检索策略选项存在', async ({ page }) => {
    await expect(page.locator('.strategy-toggle-group').getByText('自动')).toBeVisible();
    await expect(page.locator('.strategy-toggle-group').getByText('标准')).toBeVisible();
  });

  test('搜索示例查询存在', async ({ page }) => {
    await expect(page.getByText('示例查询')).toBeVisible();
  });
});